#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Reads and writes emulator state for save states. One function describes a
// piece of state for both directions, so that they cannot drift apart:
//
//     void serialize(Archive &ar) { ar(m_cycle, m_threads, m_name); }
//
// Everything is little endian, as every host is. A plain struct goes as its
// bytes, with its size in front: the hosts (x86-64 and arm64) lay them out
// alike, and a changed struct is refused instead of misread. It must not hold
// pointers, which nothing here can detect.
namespace ps2x::save
{
    struct Error : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    class Archive
    {
    public:
        // Appends to `out`, which must outlive the archive.
        explicit Archive(std::vector<uint8_t> &out) : m_out(&out) {}
        // Reads `size` bytes at `data`.
        Archive(const uint8_t *data, size_t size) : m_data(data), m_left(size) {}

        [[nodiscard]] bool loading() const { return m_out == nullptr; }
        [[nodiscard]] size_t remaining() const { return m_left; }

        template <typename... Fields>
        Archive &operator()(Fields &...fields)
        {
            (field(fields), ...);
            return *this;
        }

        // A block whose size both sides know.
        void bytes(void *data, size_t size)
        {
            if (size == 0u)
                return;
            if (m_out)
            {
                const auto *begin = static_cast<const uint8_t *>(data);
                m_out->insert(m_out->end(), begin, begin + size);
                return;
            }
            if (size > m_left)
                throw Error("the data ends too early");
            std::memcpy(data, m_data, size);
            m_data += size;
            m_left -= size;
        }

    private:
        template <typename T>
        struct IsVector : std::false_type {};
        template <typename T, typename A>
        struct IsVector<std::vector<T, A>> : std::true_type {};
        template <typename T>
        struct IsDeque : std::false_type {};
        template <typename T, typename A>
        struct IsDeque<std::deque<T, A>> : std::true_type {};
        template <typename T>
        struct IsMap : std::false_type {};
        template <typename... A>
        struct IsMap<std::map<A...>> : std::true_type {};
        template <typename... A>
        struct IsMap<std::multimap<A...>> : std::true_type {};
        template <typename... A>
        struct IsMap<std::unordered_map<A...>> : std::true_type {};
        template <typename T>
        struct IsArray : std::is_array<T> {};
        template <typename T, size_t N>
        struct IsArray<std::array<T, N>> : std::true_type {};
        template <typename T>
        struct IsAtomic : std::false_type {};
        template <typename T>
        struct IsAtomic<std::atomic<T>> : std::true_type { using Value = T; };

        template <typename T>
        static constexpr bool kScalar = (std::is_arithmetic_v<T> || std::is_enum_v<T>) && !std::is_same_v<T, bool>;

        size_t count(size_t size)
        {
            uint64_t value = size;
            bytes(&value, sizeof(value));
            // Every element takes at least a byte: a damaged count cannot ask
            // for more memory than the data could fill.
            if (loading() && value > m_left)
                throw Error("a list is longer than the data");
            return static_cast<size_t>(value);
        }

        template <typename T>
        void field(T &value)
        {
            if constexpr (requires { value.serialize(*this); })
                value.serialize(*this);
            else if constexpr (requires { serialize(*this, value); })
                serialize(*this, value);
            else if constexpr (std::is_same_v<T, bool>)
            {
                uint8_t byte = value ? 1u : 0u;
                bytes(&byte, 1u);
                if (loading())
                    value = byte != 0u;
            }
            else if constexpr (kScalar<T>)
                bytes(&value, sizeof(value));
            else if constexpr (IsAtomic<T>::value)
            {
                typename IsAtomic<T>::Value plain = value.load(std::memory_order_acquire);
                field(plain);
                if (loading())
                    value.store(plain, std::memory_order_release);
            }
            else if constexpr (std::is_same_v<T, std::string>)
            {
                const size_t size = count(value.size());
                if (loading())
                    value.resize(size);
                bytes(value.data(), size);
            }
            else if constexpr (IsVector<T>::value || IsDeque<T>::value)
                list(value);
            else if constexpr (IsMap<T>::value)
                map(value);
            else if constexpr (IsArray<T>::value)
            {
                using Element = std::remove_reference_t<decltype(value[0])>;
                if constexpr (kScalar<Element>)
                    bytes(&value[0], sizeof(value));
                else
                    for (auto &element : value)
                        field(element);
            }
            else
            {
                static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>,
                              "give this type a serialize()");
                uint32_t size = sizeof(T);
                bytes(&size, sizeof(size));
                if (size != sizeof(T))
                    throw Error("a structure has another size in this version");
                bytes(&value, sizeof(T));
            }
        }

        template <typename T>
        void list(T &values)
        {
            const size_t size = count(values.size());
            if (loading())
            {
                values.clear();
                values.resize(size);
            }
            using Element = typename T::value_type;
            if constexpr (IsVector<T>::value && kScalar<Element>)
            {
                if (loading() && size * sizeof(Element) > m_left)
                    throw Error("a list is longer than the data");
                bytes(values.data(), size * sizeof(Element));
            }
            else
                for (Element &value : values)
                    field(value);
        }

        // In key order, whatever the container's: equal states make equal data.
        template <typename T>
        void map(T &values)
        {
            using Key = typename T::key_type;
            using Value = typename T::mapped_type;
            const size_t size = count(values.size());
            if (loading())
            {
                values.clear();
                for (size_t index = 0; index < size; ++index)
                {
                    Key key{};
                    Value value{};
                    (*this)(key, value);
                    values.emplace(std::move(key), std::move(value));
                }
                return;
            }
            std::vector<std::pair<const Key *, Value *>> sorted;
            sorted.reserve(size);
            for (auto &[key, value] : values)
                sorted.emplace_back(&key, &value);
            std::stable_sort(sorted.begin(), sorted.end(),
                             [](const auto &left, const auto &right) { return *left.first < *right.first; });
            for (auto &[key, value] : sorted)
            {
                Key copy = *key;
                (*this)(copy, *value);
            }
        }

        std::vector<uint8_t> *m_out = nullptr;
        const uint8_t *m_data = nullptr;
        size_t m_left = 0u;
    };
}
