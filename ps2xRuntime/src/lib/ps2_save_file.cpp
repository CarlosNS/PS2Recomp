#include "runtime/ps2_save_state.h"

#include <algorithm>
#include <array>
#include <cstring>

// The file: a magic number, the header (what it is a save of, and the list of
// blocks) with its checksum, then the blocks, each compressed on its own.
namespace ps2x::save
{
    namespace
    {
        constexpr std::array<char, 8> kMagic = {'P', 'S', '2', 'X', 'S', 'A', 'V', 'E'};
        constexpr uint32_t kFormat = 1u;
        constexpr uint64_t kLargestBlock = 256u << 20;

        struct Entry
        {
            std::string name;
            uint32_t version = 0u;
            uint64_t size = 0u;
            uint64_t stored = 0u; // equal to size: not compressed
            uint32_t crc = 0u;

            void serialize(Archive &ar) { ar(name, version, size, stored, crc); }
        };

        struct Header
        {
            uint32_t gameCrc = 0u;
            bool pal = false;
            uint64_t vsync = 0u, unixTime = 0u;
            std::vector<Entry> entries;

            void serialize(Archive &ar) { ar(gameCrc, pal, vsync, unixTime, entries); }
        };

        uint32_t read32(const uint8_t *p)
        {
            uint32_t value;
            std::memcpy(&value, p, 4u);
            return value;
        }

        void putLength(std::vector<uint8_t> &out, size_t length)
        {
            for (; length >= 255u; length -= 255u)
                out.push_back(255u);
            out.push_back(static_cast<uint8_t>(length));
        }
    }

    // CRC-32, eight bytes a step: the states are tens of megabytes.
    uint32_t checksum(const uint8_t *data, size_t size)
    {
        static const auto tables = [] {
            std::array<std::array<uint32_t, 256>, 8> t{};
            for (uint32_t i = 0; i < 256u; ++i)
            {
                uint32_t c = i;
                for (int bit = 0; bit < 8; ++bit)
                    c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
                t[0][i] = c;
            }
            for (uint32_t i = 0; i < 256u; ++i)
                for (size_t k = 1; k < t.size(); ++k)
                    t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFu];
            return t;
        }();
        uint32_t crc = 0xFFFFFFFFu;
        for (; size >= 8u; data += 8, size -= 8u)
        {
            uint32_t low = 0, high = 0;
            std::memcpy(&low, data, 4u);
            std::memcpy(&high, data + 4, 4u);
            low ^= crc;
            crc = tables[7][low & 0xFFu] ^ tables[6][(low >> 8) & 0xFFu] ^ tables[5][(low >> 16) & 0xFFu] ^
                  tables[4][low >> 24] ^ tables[3][high & 0xFFu] ^ tables[2][(high >> 8) & 0xFFu] ^
                  tables[1][(high >> 16) & 0xFFu] ^ tables[0][high >> 24];
        }
        for (; size != 0u; ++data, --size)
            crc = (crc >> 8) ^ tables[0][(crc ^ *data) & 0xFFu];
        return ~crc;
    }

    std::vector<uint8_t> compress(const uint8_t *data, size_t size)
    {
        // The format's end conditions: the last match starts at least 12 bytes
        // before the end and leaves the last 5 bytes to literals.
        constexpr size_t kMinMatch = 4u, kLastMatchStart = 12u, kLastLiterals = 5u, kWindow = 65535u;
        constexpr uint32_t kHashBits = 14u;
        std::vector<uint32_t> table(size_t{1} << kHashBits, 0u); // position + 1
        std::vector<uint8_t> out;
        out.reserve(size / 2u + 64u);
        const auto hash = [](uint32_t value) { return (value * 2654435761u) >> (32u - kHashBits); };

        const auto sequence = [&](size_t literals, size_t literalCount, size_t offset, size_t match) {
            const size_t extra = match == 0u ? 0u : match - kMinMatch;
            out.push_back(static_cast<uint8_t>((std::min<size_t>(literalCount, 15u) << 4) | std::min<size_t>(extra, 15u)));
            if (literalCount >= 15u)
                putLength(out, literalCount - 15u);
            out.insert(out.end(), data + literals, data + literals + literalCount);
            if (match == 0u)
                return;
            out.push_back(static_cast<uint8_t>(offset));
            out.push_back(static_cast<uint8_t>(offset >> 8));
            if (extra >= 15u)
                putLength(out, extra - 15u);
        };

        size_t anchor = 0u, position = 0u, misses = 0u;
        const size_t lastStart = size > kLastMatchStart ? size - kLastMatchStart : 0u;
        while (position < lastStart)
        {
            const uint32_t here = read32(data + position);
            uint32_t &slot = table[hash(here)];
            const size_t candidate = slot;
            slot = static_cast<uint32_t>(position + 1u);
            if (candidate == 0u || position + 1u - candidate > kWindow || read32(data + candidate - 1u) != here)
            {
                // Hurry through data that does not compress.
                position += 1u + (misses++ >> 6);
                continue;
            }
            misses = 0u;
            const size_t from = candidate - 1u;
            size_t length = kMinMatch;
            const size_t limit = size - kLastLiterals - position;
            while (length + 8u <= limit && std::memcmp(data + from + length, data + position + length, 8u) == 0)
                length += 8u;
            while (length < limit && data[from + length] == data[position + length])
                ++length;
            sequence(anchor, position - anchor, position - from, length);
            position += length;
            anchor = position;
        }
        sequence(anchor, size - anchor, 0u, 0u);
        return out;
    }

    void decompress(const uint8_t *data, size_t size, uint8_t *out, size_t outSize)
    {
        const uint8_t *const end = data + size;
        size_t written = 0u;
        const auto fail = [] { throw Error("the compressed data is damaged"); };
        const auto length = [&](size_t value) {
            if (value != 15u)
                return value;
            for (;;)
            {
                if (data == end || value > outSize)
                    fail();
                const uint8_t byte = *data++;
                value += byte;
                if (byte != 255u)
                    return value;
            }
        };
        while (data != end)
        {
            const uint8_t token = *data++;
            const size_t literals = length(token >> 4);
            if (literals > static_cast<size_t>(end - data) || literals > outSize - written)
                fail();
            if (literals != 0u)
                std::memcpy(out + written, data, literals);
            data += literals;
            written += literals;
            if (data == end)
                break;
            if (end - data < 2)
                fail();
            const size_t offset = data[0] | (static_cast<size_t>(data[1]) << 8);
            data += 2;
            const size_t match = length(token & 15u) + 4u;
            if (offset == 0u || offset > written || match > outSize - written)
                fail();
            const uint8_t *from = out + written - offset;
            if (offset >= match)
                std::memcpy(out + written, from, match);
            else if (offset == 1u)
                std::memset(out + written, *from, match);
            else
                for (size_t i = 0; i < match; ++i)
                    out[written + i] = from[i];
            written += match;
        }
        if (written != outSize)
            fail();
    }

    std::vector<uint8_t> pack(const Contents &contents)
    {
        Header header{contents.gameCrc, contents.pal, contents.vsync, contents.unixTime, {}};
        std::vector<std::vector<uint8_t>> packed;
        packed.reserve(contents.blocks.size());
        size_t total = 0u;
        for (const Block &block : contents.blocks)
        {
            std::vector<uint8_t> data = compress(block.data.data(), block.data.size());
            if (data.size() >= block.data.size())
                data = block.data;
            header.entries.push_back({block.name, block.version, block.data.size(), data.size(),
                                      checksum(block.data.data(), block.data.size())});
            total += data.size();
            packed.push_back(std::move(data));
        }
        std::vector<uint8_t> headerBytes;
        Archive headerArchive(headerBytes);
        headerArchive(header);

        std::vector<uint8_t> file;
        file.reserve(headerBytes.size() + total + 64u);
        file.insert(file.end(), kMagic.begin(), kMagic.end());
        Archive ar(file);
        uint32_t format = kFormat, headerSize = static_cast<uint32_t>(headerBytes.size());
        uint32_t headerCrc = checksum(headerBytes.data(), headerBytes.size());
        ar(format, headerSize, headerCrc);
        file.insert(file.end(), headerBytes.begin(), headerBytes.end());
        for (const auto &data : packed)
            file.insert(file.end(), data.begin(), data.end());
        return file;
    }

    namespace
    {
        // Leaves `data` and `left` at the first block.
        Header readHeader(const std::vector<uint8_t> &file, const uint8_t *&data, size_t &left)
        {
            Archive ar(file.data(), file.size());
            std::array<char, 8> magic{};
            if (file.size() < magic.size())
                throw Error("this is not a saved game state");
            ar(magic);
            if (magic != kMagic)
                throw Error("this is not a saved game state");
            uint32_t format = 0u, headerSize = 0u, headerCrc = 0u;
            ar(format, headerSize, headerCrc);
            if (format != kFormat)
                throw Error("the state was saved by an incompatible version");
            data = file.data() + (file.size() - ar.remaining());
            if (headerSize > ar.remaining() || checksum(data, headerSize) != headerCrc)
                throw Error("the file is damaged");
            Header header;
            Archive headerArchive(data, headerSize);
            headerArchive(header);
            data += headerSize;
            left = ar.remaining() - headerSize;
            return header;
        }
    }

    Summary summarize(const std::vector<uint8_t> &start)
    {
        const uint8_t *data = nullptr;
        size_t left = 0u;
        const Header header = readHeader(start, data, left);
        return {header.vsync, header.unixTime};
    }

    Contents unpack(const std::vector<uint8_t> &file)
    {
        const uint8_t *data = nullptr;
        size_t left = 0u;
        Header header = readHeader(file, data, left);
        Contents contents{header.gameCrc, header.pal, header.vsync, header.unixTime, {}};
        for (Entry &entry : header.entries)
        {
            if (entry.stored > left || entry.size > kLargestBlock)
                throw Error("the file is incomplete");
            Block block{std::move(entry.name), entry.version, std::vector<uint8_t>(static_cast<size_t>(entry.size))};
            if (entry.stored != entry.size)
                decompress(data, static_cast<size_t>(entry.stored), block.data.data(), block.data.size());
            else if (entry.size != 0u)
                std::memcpy(block.data.data(), data, block.data.size());
            if (checksum(block.data.data(), block.data.size()) != entry.crc)
                throw Error("the file is damaged");
            data += entry.stored;
            left -= static_cast<size_t>(entry.stored);
            contents.blocks.push_back(std::move(block));
        }
        return contents;
    }
}
