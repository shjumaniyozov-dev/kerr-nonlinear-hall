"""Compare the double-double solver teukolsky_fast.cpp with phases computed by the 140-bit solver teukolsky.py
(data/phases_140bit/, produced with the same grid program and the option --slow)."""
import glob,os,subprocess
import numpy as np
from exact_phases import binary
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','phases_140bit');n=0;worst=0
for fn in sorted(glob.glob(os.path.join(D,'*.npz'))):
    d=np.load(fn);p=d['pts'];inp=''.join('%d %d %d\n'%(-s,l,m) for l,m in p for s in (0,1))
    r=subprocess.run([binary(),repr(float(d['a'])),repr(float(d['w']))],input=inp,capture_output=True,text=True,check=True)
    e=np.array([float(q.split()[3]) for q in r.stdout.splitlines()]).reshape(-1,2)-np.stack([d['v0'],d['v1']],1);e-=2*np.pi*np.rint(e/2/np.pi)
    n+=e.size;worst=max(worst,np.abs(e).max());print(os.path.basename(fn),e.size,'%.1e'%np.abs(e).max(),flush=True)
print('phases compared:',n,' largest difference: %.1e rad'%worst)
