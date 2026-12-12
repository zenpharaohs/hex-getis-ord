import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('selector_costs',
    Path(__file__).resolve().parents[1]/'bench/inspect_selector_costs.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class CostInspectorTests(unittest.TestCase):
    def fixture(self):
        row=dict(build_seconds=10e-6,first_query_seconds=20e-6,
            median_query_seconds=5e-6,query_seconds=[20e-6,4e-6,6e-6],
            sequence_seconds=40e-6,first_backend=0,last_backend=0,chosen_backends=[0,0,0])
        rows={k:copy.deepcopy(row) for k in module.BACKENDS}
        rows['auto_reuse'].update(last_backend=2,chosen_backends=[2,2,2])
        return dict(status='passed',context_seconds={'auto':6.8},
                    cases=[dict(layout='uniform',n=49,radius=.12,backends=rows)])

    def test_units_and_sequence_deltas(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output): module.inspect(self.fixture(),switches_only=True)
        s=output.getvalue()
        self.assertIn('6800.000',s)
        self.assertIn('40.00',s)
        self.assertIn('gpu/gpu/gpu',s)
        self.assertIn('Cases displayed: 1',s)
        self.assertIn('not confidence intervals',s)

    def test_filters_and_failed_audit(self):
        r=self.fixture(); r['cases'][0]['n']=2000
        output=io.StringIO()
        with contextlib.redirect_stdout(output): module.inspect(r)
        self.assertIn('Cases displayed: 0',output.getvalue())
        r['status']='running'
        with self.assertRaises(ValueError): module.inspect(r)


if __name__=='__main__': unittest.main()
