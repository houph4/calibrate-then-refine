"""Check manuscript aggregates using only the Python standard library."""
import csv, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = ROOT / 'results'

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def check(label, actual, expected, places=2):
    rounded = [round(x, places) for x in actual]
    if rounded != expected:
        raise ValueError(f'{label}: {rounded} vs {expected}')
    print(f'PASS  {label}: {rounded}')

bop = json.loads((data/'benchmark_table.json').read_text())['rows']
bop = [r for r in bop if r['q'] in (0.85, 1.15)]
check('BOP dataset-scale pairs', [len(bop),len(set((r['dataset'],r['q']) for r in bop))], [10,10])
check('BOP mean pose AR (%)', [statistics.mean(r[k] for r in bop) for k in ('WAPR','Proposed')], [73.66,85.51])

gen = rows(data/'generated_meshes.csv')
def mean_mesh(method, metric):
    values = [float(r[metric]) for r in gen if r['method']==method and r['object_id']=='all'
              and r['source'] not in ('RGB','RGB-D','All','gt_cad') and r['views']=='600']
    if len(values)!=8:
        raise ValueError('Expected eight mesh settings')
    return statistics.mean(values)

for key, expected in [('size_mae_pct',[22.14,13.34]), ('AR_VSD_actual_surface_pct',[34.87,51.45]), ('AR_pose_proxy_pct',[62.73,67.17])]:
    check('Generated meshes '+key,[mean_mesh(method,key) for method in ('native','ours')],expected)
def group_by_input(suffix):
    def group(method):
        return {r['source']: float(r['AR_pose_proxy_pct']) for r in gen
                if r['method']==method and r['object_id']=='all' and r['views']=='600'
                and r['source'].endswith(suffix)}
    a,b=group('native'), group('ours')
    if set(a)!=set(b) or len(a)!=4:
        raise ValueError("Expected four matched generators")
    return [statistics.mean(a.values()), statistics.mean(b.values()), sum(b[x]>a[x] for x in a)]

check('RGB mesh pose AR and improved settings', group_by_input('_rgb'), [50.51,58.48,4])
check('RGB-D mesh pose AR and improved settings', group_by_input('_rgbd'), [74.96,75.86,2])
work = rows(data/'workcells.csv')
n = sum(int(r['scheduled_per_method']) for r in work)
check('Workcells and scheduled targets', [len(work),n], [20,5120])
check('MuJoCo completion (%)', [100*sum(int(r[k]) for r in work)/n for k in ('WAPR','Scalar_WAPR','Ours')], [23.77,29.22,70.04])
track = rows(data/'tracking.csv')
for i, counts in enumerate([(16,.754,.912),(21,.528,.782),(60,.760,.925)],1):
    sequence = [r for r in track if int(r['seq'])==i]
    check(f'Tracking {i} (n, WAPR IoU, calibrated IoU)',[len(sequence)]+[statistics.mean(float(r[k]) for r in sequence) for k in ('wapr_iou','ours_iou')],list(counts),3)
trials = rows(data/'physical_trials.csv')
for method, expected in [('WAPR',[1,10,0,11,30]),('WAPR+Ours',[10,9,9,28,30])]:
    group = sorted([r for r in trials if r['method']==method], key=lambda r:int(r['scale_percent']))
    if [int(r['scale_percent']) for r in group]!=[80,100,120] or any(int(r['trials'])!=10 for r in group):
        raise ValueError('Unexpected trial groups')
    successes = [int(r['seated']) for r in group]
    check(method+' pin assembly (80%, 100%, 120%, seated, attempted)',successes+[sum(successes),sum(int(r['trials']) for r in group)],expected)
