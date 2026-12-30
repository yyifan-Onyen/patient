"""Data-to-TikZ for the verification paper, no intermediate rasterization."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .analysis import HERE
from .sample import OUT
from .assessment import TRIALS

PAPER=Path('docs/paper/binding')
TRAJ=OUT/'trajectories'


def polyline(values,x,y,width,height,scale):
    n=len(values)
    assert all(0<=v<=scale for v in values),max(values)
    return ' '.join(f'({x+(i+.5)*width/n:.4f},{y+v*height/scale:.4f})' for i,v in enumerate(values))


def signal(trials):
    series=[('base','paired','Paired','teal!88!black','solid'),
            ('base','shuffle','Shuffled','ochre!94!black','dash pattern=on 4pt off 1.8pt'),
            ('recall','paired','Recall, paired','ink','dash pattern=on .9pt off 1.5pt')]
    s=[r'\begin{figure*}[t]',r'\centering',
       r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round,line join=round]']
    # Coordinates are bin centers. Axis labels are true update counts.
    y0=.44
    h=1.74
    w=6.72
    hspace=7.93
    obs={}
    for b in (4,8):
        for mode,m,*_ in series:
            for t in trials:
                steps=json.loads((TRAJ/f'{mode}-{b}-{m}-{t}.json').read_text())['steps']
                assert len(steps)==96
                for v in ['yes','mixed']:
                    obs[b,mode,m,t,v]=[mean(x[v] for x in steps[j:j+4])/(256 if v=='yes' else 32) for j in range(0,96,4)]
    highest=max(x for k,z in obs.items() if k[-1]=='mixed' for x in z)
    ceiling=max(.4,math.ceil(highest*5)/5)
    for col,b in enumerate((4,8)):
        x=.81+hspace*col
        s.append(r'\node[anchor=west,inner sep=0pt,font=\sffamily\bfseries\small] at '+f'({x},5.01)'+r'{Qwen3-'+str(b)+r'B};')
        for row,(v,scale,label) in enumerate((('yes',1,'Agreement'),('mixed',ceiling,'Mixed groups'))):
            y=y0+2.31*(1-row)
            for cut in [0,.5,1]:
                mark=y+h*cut
                s.append(r'\draw[ink!22,line width=.34pt] '+f'({x:.3f},{mark:.3f})--({x+w:.3f},{mark:.3f});')
                s.append(r'\node[anchor=east,inner sep=1.5pt,font=\sffamily\footnotesize] at '+f'({x},{mark:.3f})'+'{'+str(round(100*cut*scale))+r'\%};')
            s.append(r'\node[anchor=west,inner sep=0pt] at '+f'({x},{y+h+.19:.3f})'+'{'+label+'};')
            if row:
                for j in (0,16,32,48,64,80,96):
                    z=x+j/96*w
                    s.append(r'\node[anchor=north,inner sep=2pt,font=\sffamily\footnotesize] at '+f'({z:.3f},{y})'+'{'+str(j)+'};')
                s.append(r'\node[anchor=north,inner sep=0pt] at '+f'({x+w/2:.3f},{y-.43:.3f})'+r'{Training update};')
            for mode,m,_,color,style in series:
                paths=[obs[b,mode,m,t,v] for t in trials]
                if len(paths)>1:
                    for line in paths:
                        s.append(r'\draw['+color+r'!44,'+style+r',line width=.51pt] plot coordinates {'+polyline(line,x,y,w,h,scale)+'};')
                main=list(map(mean,zip(*paths,strict=True)))
                s.append(r'\draw['+color+','+style+r',line width=1.14pt] plot coordinates {'+polyline(main,x,y,w,h,scale)+'};')
    for x,(_,_,title,color,style) in zip((4.08,6.91,10.2),series):
        s.append(r'\draw['+color+','+style+r',line width=1.25pt] '+f'({x:.2f},5.56)--({x+.71:.2f},5.56);')
        s.append(r'\node[anchor=west,inner sep=0pt] at '+f'({x+.87:.2f},5.56)'+'{'+title+'};')
    about=(r'Thick curves average three seeds. Thin curves give individual runs.' if len(trials)==3 else
           r'The curves show the first training run (seed 27).')
    s.extend([r'\end{tikzpicture}',
          r'\caption{Responses during training. Agreement is the fraction of replies rendered as an unqualified yes. '
          r'A mixed group contains at least one success and one failure among eight replies. Each point pools four updates. '
          r'The two direct policies differ in whose survey scores they use. Recall with paired sampling changes the response interface. '+about+r'}',
          r'\label{fig:training}',r'\end{figure*}'])
    return '\n'.join(s)+'\n'


def development():
    names=[('frozen/base','Frozen'),('frozen/recall','Frozen, recall'),
           ('base/paired','Paired'),('base/shuffle','Shuffled'),('base/uniform','Uniform'),('base/vanilla','Vanilla'),
           ('recall/paired','Recall, paired'),('recall/shuffle','Recall, shuffled'),
           ('recall/uniform','Recall, uniform'),('recall/vanilla','Recall, vanilla')]
    s=[r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
       r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}',r'\toprule',
       r'Policy & Confirm & Correct & Joint\\',r'\midrule']
    sizes=[]
    for b in (4,8):
        z=json.loads((HERE/'dev'/f'scores-{b}.json').read_text())['data']['main']
        if not all(m in z and 27 in z[m]['seeds'] for m,_ in names):continue
        if sizes:s.append(r'\midrule')
        sizes.append(b)
        s.append(r'\multicolumn{4}{@{}l}{\textit{Qwen3-'+str(b)+r'B}}\\')
        for i,(m,name) in enumerate(names):
            if i in (2,6):s.append(r'\addlinespace[2pt]')
            v=z[m]['unpooled']
            j=z[m]['seeds'].index(27)
            s.append(name+' & '+' & '.join(f"{100*v[k][j]:.1f}" for k in ['confirmed','corrected','joint'])+r'\\')
    assert sizes
    s.extend([r'\bottomrule',r'\end{tabular*}',
              r'\caption{First development run (seed 27). Confirmation and specific correction rates use '
              r'true and false suggestions, respectively. Joint success requires all four responses. '
              r'All values are percentages over 240 synthetic episodes from 60 sources.}',
              r'\label{tab:first}',r'\end{table}'])
    return '\n'.join(s)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all-seeds',action='store_true')
    p.add_argument('--figure-only',action='store_true')
    a=p.parse_args()
    trials=TRIALS if a.all_seeds else (27,)
    if not a.figure_only:(PAPER/'first.tex').write_text(development())
    (PAPER/'dynamics.tex').write_text(signal(trials))
