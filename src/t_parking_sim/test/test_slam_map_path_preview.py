import importlib.util
from pathlib import Path
import sys
import unittest


SCRIPT = Path(__file__).parents[1] / 'scripts' / 'slam_map_path_preview.py'
SPEC = importlib.util.spec_from_file_location('slam_map_path_preview', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TestSlamMapPathPreview(unittest.TestCase):
    def test_bundled_maps_detect_and_plan_from_both_sides(self):
        maps = Path(__file__).parents[1] / 'maps'
        for name in ('real_parking_map.yaml', 't_parking_exam_map.yaml'):
            data = MODULE.load_map(str(maps / name))
            geometry = MODULE.detect_t_geometry(data, 1.4)
            for side in ('left', 'right'):
                forward, reverse = MODULE.make_paths(
                    data, geometry, side, 1.4, 0.8, 0.58, 27.0, 0.05)
                self.assertGreater(len(forward), 2)
                self.assertGreater(len(reverse), 20)


if __name__ == '__main__':
    unittest.main()
