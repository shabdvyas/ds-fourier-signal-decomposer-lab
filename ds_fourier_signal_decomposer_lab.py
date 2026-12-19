#!/usr/bin/env python3
"""Discrete Fourier Transform from scratch: decompose a mixed signal into frequencies and filter noise."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def dft(x):
    n=len(x); out=[]
    for k in range(n):
        re=sum(x[t]*math.cos(2*math.pi*k*t/n) for t in range(n))
        im=-sum(x[t]*math.sin(2*math.pi*k*t/n) for t in range(n))
        out.append(complex(re,im))
    return out

def idft(X):
    n=len(X); out=[]
    for t in range(n):
        val=sum(X[k]*complex(math.cos(2*math.pi*k*t/n),math.sin(2*math.pi*k*t/n)) for k in range(n))/n
        out.append(val.real)
    return out

def magnitudes(X): return [abs(v)/len(X) for v in X]

def dominant_frequencies(X,fs,top=4):
    mags=magnitudes(X); half=len(X)//2
    ranked=sorted(range(1,half),key=lambda k:-mags[k])[:top]
    return [(k*fs/len(X),2*mags[k]) for k in sorted(ranked)]

def lowpass(X,cutoff_bin):
    n=len(X)
    return [v if (k<=cutoff_bin or k>=n-cutoff_bin) else 0j for k,v in enumerate(X)]

def main():
    print("=== Fourier Signal Decomposer Lab ===")
    fs,n=64,128
    clean=[math.sin(2*math.pi*3*t/fs)+0.6*math.sin(2*math.pi*9*t/fs) for t in range(n)]
    noisy=[clean[t]+random.gauss(0,0.45) for t in range(n)]
    X=dft(noisy)
    print("Dominant frequencies found (Hz, amplitude):")
    for hz,amp in dominant_frequencies(X,fs): print(f"  {hz:5.1f} Hz  amp={amp:.3f}")
    print(f"Noisy signal RMSE vs clean: {rmse(clean,noisy):.3f}")
    for cutoff in (6,12,20):
        filtered=idft(lowpass(X,cutoff))
        print(f"Low-pass keep bins<={cutoff}: RMSE vs clean = {rmse(clean,filtered):.3f}")
    exact=idft(X)
    print(f"Round-trip DFT->IDFT max error: {max(abs(a-b) for a,b in zip(noisy,exact)):.2e}")
    mags=magnitudes(X)
    print("Spectrum (first 16 bins):",fmt(mags[:16]))

if __name__=="__main__":
    main()
