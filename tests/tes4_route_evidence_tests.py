import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('route', Path(__file__).resolve().parents[1] / 'scripts/tes4_route_evidence.py')
route = importlib.util.module_from_spec(spec)
spec.loader.exec_module(route)

LOG = '''createInstance (validation=on, debugUtils=on)
cell-evidence event=resident world=60 cell=100 x=-47 z=7 renderable=1
cell-evidence event=evicted world=60 cell=100 x=-47 z=7
cell-evidence event=resident world=60 cell=100 x=-47 z=7 renderable=1
capture-evidence tourElapsed=45 tourDuration=45 settled=1 loaded=2 evicted=1 loading=0 loadFailures=0 missing=0 nodeParseFails=0 droppedLayers=0
'''


class EvidenceTests(unittest.TestCase):
    def test_identified_reentry(self):
        report = route.analyze(LOG)
        self.assertTrue(report['passed'], report)
        self.assertEqual(report['reloaded_cells'], [(60, 100, -47, 7)])

    def test_fail_closed(self):
        for log in ('', LOG.replace('validation=on', 'validation=off'),
                    LOG.replace('tourElapsed=45', 'tourElapsed=3'),
                    LOG.replace('settled=1', 'settled=0'),
                    LOG.replace('loadFailures=0', 'loadFailures=1'),
                    LOG + 'Validation Error: stale binding',
                    LOG.replace('event=evicted', 'event=resident'),
                    LOG.replace('world=60 cell=100 x=-47 z=7 renderable=1\ncapture',
                                'world=61 cell=100 x=-47 z=7 renderable=1\ncapture')):
            with self.subTest(log=log):
                self.assertFalse(route.analyze(log)['passed'])


if __name__ == '__main__':
    unittest.main()
