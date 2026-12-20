from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import sys


def split(path):
    data = np.fromfile(path, dtype=[('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')],offset=84)
    v, idx = np.unique(data['v'].reshape(-1,3),axis=0,return_inverse=True)
    a,b,c = idx.reshape(-1,3).T
    graph = coo_matrix((np.ones(len(a)*2), (np.r_[a,b],np.r_[b,c])),shape=(len(v),len(v)))
    n, label = connected_components(graph,directed=False)
    for i in range(n):
        t = data['v'][label[a]==i]
        if len(t)<30: continue
        lo, hi = t.min((0,1)), t.max((0,1))
        print(i,len(t),lo,hi,hi-lo)
        yield i,t

if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True)
    parts=dict(split(sys.argv[1]))
    fixed = next(t for t in parts.values() if np.allclose(np.ptp(t,axis=(0,1)),[105.43,52,65.2],atol=.02))
    moving = next(t for t in parts.values() if np.allclose(np.ptp(t,axis=(0,1)),[93.03,48.23,20],atol=.02))
    np.savez_compressed(Path(__file__).resolve().parents[1]/'source'/'jaws.npz',fixed=fixed,moving=moving)
