"""Exhaustively audit all different-hair segment pair distances, independent of broad phase."""
import json,argparse
import numpy as np
def exact_segment_distances(P):
 H,N,_=P.shape
 A=P[:,:-1].reshape(-1,3);B=P[:,1:].reshape(-1,3);U=B-A
 ii,jj=np.triu_indices(len(A),1);mask=ii//(N-1)!=jj//(N-1);ii=ii[mask];jj=jj[mask]
 x=A[ii];y=A[jj];u=U[ii];v=U[jj];w=x-y
 a=np.sum(u*u,axis=1);b=np.sum(u*v,axis=1);c=np.sum(v*v,axis=1);d=np.sum(w*u,axis=1);e=np.sum(w*v,axis=1);D=a*c-b*b
 def dist(s,t):return np.sum((w+s[:,None]*u-t[:,None]*v)**2,axis=1)
 z=np.zeros_like(a);o=np.ones_like(a)
 choices=[dist(z,np.clip(e/c,0,1)),dist(o,np.clip((b+e)/c,0,1)),dist(np.clip(-d/a,0,1),z),dist(np.clip((b-d)/a,0,1),o)]
 s=(b*e-c*d)/np.maximum(D,1e-20);t=(a*e-b*d)/np.maximum(D,1e-20)
 choices.append(np.where((D>1e-18)&(s>=0)&(s<=1)&(t>=0)&(t<=1),dist(s,t),np.inf))
 return np.sqrt(np.minimum.reduce(choices))
def audit(r):
 diameter=2*r['radius_px'];ini=exact_segment_distances(np.array(r['initial_positions']));rest=np.array(r['rest_lengths']);out=[]
 for f in r['frames']:
  P=np.array(f['positions']);d=exact_segment_distances(P)
  out.append(dict(phase=f['phase'],pairs=len(d),min_distance=float(d.min()),penetrating=int(np.sum(d<diameter-1e-7)),max_penetration=float(max(0,diameter-d.min())),max_length_relative_error=float(np.max(abs(np.linalg.norm(np.diff(P,axis=1),axis=2)-rest)/rest)),plane_violation=float(max(0,r['radius_px']-P[:,:,2].min()))))
 return dict(diameter=diameter,initial_min_distance=float(ini.min()),initial_pair_count=len(ini),initial_violations=int(np.sum(ini<diameter)),frames=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args();json.dump(audit(json.load(open(a.input))),open(a.output,'w'),indent=2)
