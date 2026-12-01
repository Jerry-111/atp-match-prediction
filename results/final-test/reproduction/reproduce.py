"""Run from a fresh, pinned checkout after installing modeling dependencies."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

repo = Path.cwd()
kit = Path(__file__).resolve().parent
python = sys.executable
out = repo.parent / 'finalrun'
commit = 'a28d85decd72b9f25cf263827178a8a0f3bd6ebb'

def run(*args):
    print('+', *map(str,args), flush=True)
    subprocess.run(args, check=True)

def module(name,*args):
    run(python,'-m',name,*args)

def assert_hash(name,expected):
    actual=hashlib.sha256((repo/'data/processed'/name).read_bytes()).hexdigest()
    if actual!=expected:
        raise RuntimeError(f'{name}: expected {expected}, got {actual}')

if sys.version_info[:2]!=(3,12) or sys.platform!='darwin':
    raise RuntimeError('This run requires macOS and Python 3.12')
if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!=commit:
    raise RuntimeError('Checkout does not match the audited commit')

runtime=repo.parent/'runtime'
for var,subdir in [('MPLCONFIGDIR','matplotlib'),('JUPYTER_RUNTIME_DIR','jupyter'),
                   ('IPYTHONDIR','ipython'),('XDG_CACHE_HOME','cache')]:
    os.environ[var]=str(runtime/subdir)

baseline=subprocess.check_output([python,'scripts/baseline.py'],text=True)
print(baseline)
required=['Warmup eligible: 2,507','Train eligible: 16,186','Validation eligible: 2,588',
          'Test eligible: 5,088','2023 higher-ranked player: 1,640/2,588 correct (63.37%)']
if any(line not in baseline for line in required):
    raise RuntimeError('Baseline disagrees with the approved split or score')
module('scripts.prepare_data')
assert_hash('model_input.csv','b61a52744fd337eede9c5cc03203287c1a284df847ace3908cfb41882ea3fadf')
module('scripts.prepare_features')
assert_hash('model_features.csv','6291a9b51f5aac5d12cf1611c1d89df34350a4f2111d20997ab007c496207d27')
module('pytest','-q')
run(python,kit/'restore_archives.py')
run(python,kit/'verify_development.py')
for runner in ('model_report','report_round2','report_round3','report_round4'):
    module('scripts.'+runner)
run('git','apply','--check',kit/'evaluator.patch')
run('git','apply',kit/'evaluator.patch')
module('pytest','-q')
run(python,kit/'check_static.py')
module('scripts.evaluate_final','--out',out,'--workers','2')
module('scripts.predict_frozen','--features',out/'final_features.csv','--output',out/'cli_round1.csv')
module('scripts.train_round4','--predict-features',out/'final_features.csv')
run(python,kit/'check_outputs.py','--out',out)
