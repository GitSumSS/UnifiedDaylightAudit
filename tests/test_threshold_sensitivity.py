import sys
import unittest
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import threshold_sensitivity as ts

class ThresholdSensitivityTests(unittest.TestCase):
    def test_250_lx_reproduces_baseline_minority_share(self):
        # Complete 2^7 factorial grid; 8 of 128 settings fail at 250 lx.
        from itertools import product
        rows=[]
        for levels in product([0,1], repeat=7):
            row=dict(zip(ts.FACTORS,levels))
            row['medi_lx']=100.0 if sum(levels)>=6 else 300.0
            rows.append(row)
        df=pd.DataFrame(rows)
        summary, indices=ts.analyse(df,[250])
        self.assertAlmostEqual(summary.iloc[0]['minority_share'],8/128)
        self.assertAlmostEqual(summary.iloc[0]['pairwise_disagreement'],2*(8/128)*(120/128))
        self.assertTrue(((indices.first_order_index>=0)&(indices.first_order_index<=1)).all())
        self.assertTrue(((indices.total_order_index>=0)&(indices.total_order_index<=1)).all())

    def _grid(self):
        import numpy as np
        from itertools import product
        g=pd.DataFrame([dict(zip(ts.FACTORS,l)) for l in product([0,1],repeat=7)])
        g['medi_lx']=np.linspace(100,1000,len(g))
        return g

    def test_share_within_margins(self):
        g=self._grid()
        s,_=ts.analyse(g,[500],margins=(0.1,0.2))
        for pct,m in ((10,0.1),(20,0.2)):
            expected=float(((g.medi_lx>=(1-m)*500)&(g.medi_lx<=(1+m)*500)).mean())
            self.assertAlmostEqual(s.iloc[0][f'share_within_{pct}pct'],expected)

    def test_sums_and_label_changes(self):
        g=self._grid()
        s,f=ts.analyse(g,[200,300,500])
        row=s[s.threshold_lx==300].iloc[0]
        self.assertAlmostEqual(row.sum_first_order,f[f.threshold_lx==300].first_order_index.sum())
        self.assertLessEqual(row.sum_first_order,1.0+1e-9)
        self.assertGreaterEqual(row.sum_total_order,row.sum_first_order-1e-9)
        self.assertEqual(int(s[s.threshold_lx==200].n_label_changes_to_next_threshold.iloc[0]),int(((g.medi_lx>=200)&(g.medi_lx<300)).sum()))
        self.assertTrue(pd.isna(s[s.threshold_lx==500].n_label_changes_to_next_threshold.iloc[0]))
        self.assertEqual(int(s.n_pass.iloc[0]+s.n_fail.iloc[0]),len(g))

if __name__=='__main__': unittest.main()
