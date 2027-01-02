"""Check what compile_vu_static.py resolves ahead of time in VU1 microcode."""

import importlib.util
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "compile_vu_static.py"
FIXTURES = ROOT / "ps2xTest" / "data" / "vu_programs.py"

spec = importlib.util.spec_from_file_location("vu_programs", FIXTURES)
vu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vu)

NOP = (vu.LOWER_NOP, vu.UPPER_NOP)
END = (vu.LOWER_NOP, vu.UPPER_NOP | vu.E_BIT)


def compile_pairs(directory, pairs, entries):
    """Compile one code image holding pairs from index 0; the output and the code."""
    words = list(pairs) + [NOP] * (vu.PAIRS - len(pairs))
    (directory / "vu1-test.code").write_bytes(b"".join(struct.pack("<II", *pair) for pair in words))
    (directory / "entries.txt").write_text("".join(f"test {index * 8:x}\n" for index in entries))
    return compile_directory(directory, directory / "out")


def compile_directory(profiles, output):
    result = subprocess.run([sys.executable, str(SCRIPT), "--output", str(output / "vu_static.inc"),
                             "--shards", "2", str(profiles)], capture_output=True, text=True)
    text = "".join(path.read_text() for path in sorted(output.glob("vu_static_[0-9].cpp")))
    return result, text


class CompileVuStaticTests(unittest.TestCase):
    def test_fixture_programs_compile_and_the_output_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run([sys.executable, str(FIXTURES), str(root / "fixtures")], check=True)
            outputs = []
            for name in ("a", "b"):
                result, _ = compile_directory(root / "fixtures", root / name)
                self.assertEqual(result.returncode, 0, result.stderr)
                outputs.append({path.name: path.read_text() for path in (root / name).iterdir()})
            self.assertEqual(outputs[0], outputs[1])
            compiled, programs = map(int, re.search(r"(\d+) of (\d+) programs", result.stdout).groups())
            self.assertGreater(compiled, programs // 2)

    def test_a_loop_is_compiled_for_each_state_it_is_entered_in_and_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            pairs = [NOP] * 8
            pairs[0] = (vu.immediate15(0x08, 2, 0, 5), vu.UPPER_NOP)       # IADDIU vi2, vi0, 5
            pairs[1] = (vu.immediate15(0x09, 2, 2, 1), vu.UPPER_NOP)       # ISUBIU vi2, vi2, 1
            pairs[3] = (vu.branch(0x29, 0, 2, 1 - 4), vu.UPPER_NOP)        # IBNE vi2, vi0, 1
            pairs[5] = END
            result, text = compile_pairs(Path(directory), pairs, [0])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("1 of 1 programs", result.stdout)
            self.assertRegex(text, r"if \(taken\) goto \w+;")
            # Two rounds before it goes back.
            self.assertRegex(text, r"\nif \(taken\) \{\n\{\n")
            self.assertIn("goto ended;", text)
            self.assertNotIn("goto left;", text)

    def test_a_call_to_an_unknown_address_goes_to_the_recorded_subroutines(self):
        pairs = [NOP] * 24
        pairs[0] = (vu.branch(0x25, vu.LINK, vu.TARGET), vu.UPPER_NOP)     # JALR
        pairs[2] = END
        pairs[20] = (vu.branch(0x24, 0, vu.LINK), vu.UPPER_NOP)            # JR
        leave = "state.pc = static_cast<uint32_t>(jump) * 8u; goto left;"
        for entries, subroutines in (([0], 0), ([0, 20], 1)):
            with tempfile.TemporaryDirectory() as directory:
                result, text = compile_pairs(Path(directory), pairs, entries)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"1 of 1 programs with {subroutines} shared subroutines", result.stdout)
                self.assertIn(leave, text)
                self.assertEqual("case 20:" in text, bool(subroutines))

    def test_programs_and_the_subroutines_they_call_by_address_are_paired_freely(self):
        def image(step, register):
            pairs = [NOP] * 48
            pairs[0] = (vu.immediate15(0x08, 2, 0, step), vu.UPPER_NOP)     # IADDIU vi2, vi0, step
            pairs[1] = (vu.immediate15(0x08, vu.TARGET, 0, 20), vu.UPPER_NOP)
            pairs[2] = (vu.branch(0x25, vu.LINK, vu.TARGET), vu.UPPER_NOP)  # JALR
            pairs[4] = END
            pairs[20] = (vu.immediate15(0x08, register, 0, 9), vu.UPPER_NOP)
            pairs[21] = (vu.branch(0x24, 0, vu.LINK), vu.UPPER_NOP)         # JR
            return b"".join(struct.pack("<II", *pair) for pair in pairs + [NOP] * (vu.PAIRS - len(pairs)))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vu1-a.code").write_bytes(image(1, 3))
            (root / "vu1-b.code").write_bytes(image(2, 4))
            (root / "entries.txt").write_text("a 0\nb 0\n")
            result, text = compile_directory(root, root / "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("with 2 shared subroutines from 2 images", result.stdout)
            functions = text.split("bool program_")[1:]
            self.assertEqual(len(functions), 2)
            for function in functions:
                # Region 0 is the program; either subroutine can be the one loaded.
                self.assertIn("if (context.regions.has(1u)) goto", function)
                self.assertIn("if (context.regions.has(2u)) goto", function)
                self.assertIn("goto left;", function)

    def test_the_tracked_copy_says_which_registers_a_block_reads_and_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            pairs = [NOP] * 8
            pairs[0] = (vu.immediate15(0x08, 2, 3, 5), vu.UPPER_NOP)       # IADDIU vi2, vi3, 5
            pairs[1] = (vu.immediate15(0x08, 4, 2, 1), vu.UPPER_NOP)       # IADDIU vi4, vi2, 1
            pairs[2] = END
            result, text = compile_pairs(Path(directory), pairs, [0])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("touchRegisters", text)
            tracked = (Path(directory) / "out" / "vu_static_tracked.cpp").read_text()
            # vi2 is written here before it is read.
            self.assertIn("touchRegisters(0x0ull, 0x0ull, 0x8ull, 0x0ull, 0x0ull, 0x14ull, 0x0ull, 0x0ull, 0x14ull);", tracked)
            self.assertIn("bool program_0_tracked(", tracked)

    def test_a_program_that_reads_the_flags_of_the_one_before_is_left_out(self):
        with tempfile.TemporaryDirectory() as directory:
            pairs = [NOP] * 4
            pairs[0] = ((0x1A << 25) | (2 << 16) | (3 << 11), vu.UPPER_NOP)  # FMAND vi2, vi3
            pairs[1] = END
            result, _ = compile_pairs(Path(directory), pairs, [0])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("left out: reads MAC flags set before the program started", result.stdout)
            self.assertIn("0 of 1 programs", result.stdout)


if __name__ == "__main__":
    unittest.main()
