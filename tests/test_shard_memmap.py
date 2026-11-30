import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import shard_memmap, unshard_memmap


class ShardRoundTripTest(unittest.TestCase):
    @patch.object(shard_memmap, "SHARD_SIZE", 4)
    def test_round_trip(self):
        for size, expected_sizes in ((4, [4]), (7, [4, 3]), (8, [4, 4])):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "sample.bin"
                source.write_bytes(bytes(range(size)))
                shards = root / "shards"
                shards.mkdir()
                output = root / "output"
                output.mkdir()

                shard_memmap.shard(str(source), str(shards))
                files = sorted(shards.iterdir())
                last = len(expected_sizes) - 1
                self.assertEqual(
                    [path.name for path in files],
                    [f"sample-{i:05}-of-{last:05}.bin" for i in range(last + 1)],
                )
                self.assertEqual([path.stat().st_size for path in files], expected_sizes)
                unshard_memmap.unshard(str(files[0]), len(files), str(output))
                self.assertEqual((output / source.name).read_bytes(), source.read_bytes())
