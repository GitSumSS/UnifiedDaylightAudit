"""Collect manuscript-facing CSV tables from a completed UnifiedDaylightAudit core run."""
from pathlib import Path
import argparse, shutil, json

def main(run_dir: Path, out_dir: Path):
    run_dir=run_dir.resolve(); out_dir=out_dir.resolve()
    if not (run_dir/'run_summary.json').exists(): raise SystemExit(f'No completed run_summary.json in {run_dir}')
    if out_dir == run_dir or run_dir in out_dir.parents: raise SystemExit('Choose an output folder outside the run folder, e.g. manuscript_tables/')
    if out_dir.exists() and any(out_dir.iterdir()): raise SystemExit(f'Output folder must be empty/new: {out_dir}')
    out_dir.mkdir(parents=True,exist_ok=True)
    candidates=[
      'audit/melanopic_specifications.csv','audit/factor_attribution.csv','audit/declaration_sufficiency_curve.csv',
      'unified_control_grid/unified_scenario_grid.csv','unified_control_grid/unified_seed_level_results.csv',
      'unified_control_grid/numerical_resolution_sensitivity.csv','unified_control_grid/factor_attribution_three_way_audit.csv',
      'unified_control_grid/factor_attribution_binary_audits.csv','unified_control_grid/controller_comparison_three_way_declaration_curve.csv',
      'unified_control_grid/controller_comparison_binary_declaration_curve.csv','unified_control_grid/circadian_occupied_time_declaration_curve.csv',
      'unified_control_grid/glare_solar_occupied_time_declaration_curve.csv']
    copied=[]
    for rel in candidates:
      src=run_dir/rel
      if src.exists():
        dst=out_dir/Path(rel).name
        shutil.copy2(src,dst); copied.append(dst.name)
    for rel in ['run_summary.json','run_metadata.json','reference_metadata.json','audit/melanopic_audit_summary.json','unified_control_grid/unified_control_grid_summary.json','unified_control_grid/controller_comparison_three_way_primary_audit.json','unified_control_grid/numerical_resolution_sensitivity_summary.json']:
      src=run_dir/rel
      if src.exists():
        dst=out_dir/(Path(rel).stem+'.json'); shutil.copy2(src,dst); copied.append(dst.name)
    (out_dir/'TABLE_EXPORT_INDEX.txt').write_text('Freshly exported from run folder: '+run_dir.name+'\nFiles:\n'+'\n'.join(sorted(copied))+'\n',encoding='utf-8')
    print(f'Exported {len(copied)} fresh data/summary files to {out_dir}')
if __name__=='__main__':
  p=argparse.ArgumentParser(); p.add_argument('--run-dir',required=True,type=Path); p.add_argument('--out-dir',required=True,type=Path); a=p.parse_args(); main(a.run_dir,a.out_dir)
