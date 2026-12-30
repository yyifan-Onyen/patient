"""Training-form audit, plotting only prespecified single-run trajectories."""
from .plots import PAPER,polyline
from .filled import history,HERE
import json
from statistics import mean


def example():
    name='recall-8-vanilla-27'
    data=history(name)
    assert data['n']==128
    curves={}
    for token in ['reward','factual','completed']:
        curves[token]=[mean(z.get(token,0) for z in data['steps'][j:j+4])/256 for j in range(0,128,4)]
    assert all(z>=w for w,z in zip(curves['reward'],curves['factual']))
    out=[r'\begin{figure}[t]',r'\centering',
         r'\begin{tikzpicture}[x=1cm,y=1cm,text=ink,line join=round,line cap=round,font=\sffamily\scriptsize]']
    x=.84
    y=.62
    w=6.45
    h=2.25
    for v in range(5):
        height=y+h*v/4
        out.append(r'\draw[ink!23,line width=.32pt] '+f'({x},{height})--({x+w},{height});')
        out.append(r'\node[anchor=east,inner sep=2pt] at '+f'({x},{height})'+'{'+str(25*v)+r'\%};')
        xval=x+w*v/4
        out.append(r'\node[anchor=north,inner sep=2pt] at '+f'({xval},{y})'+'{'+str(32*v)+'};')
    out.append(r'\node[anchor=north,font=\sffamily\footnotesize,inner sep=0pt] at (4.05,.20){Training update};')
    for idx,(k,title,style) in enumerate([
            ('factual','Word or filled sentence',r'teal!86!black,line width=1.15pt'),
            ('reward','Word only',r'ochre!93!black,line width=1.3pt,dash pattern=on 3.8pt off 1.6pt')]):
        out.append(r'\draw['+style+'] plot coordinates {'+polyline(curves[k],x,y,w,h,1.)+'};')
        left=(.76,4.96)[idx]
        out.append(r'\draw['+style+'] '+f'({left:.3f},3.25)--({left+.7:.3f},3.25);')
        out.append(r'\node[anchor=west,inner sep=0pt,font=\sffamily\footnotesize] at '+f'({left+.83:.3f},3.25)'+'{'+title+'};')
    out.extend([r'\end{tikzpicture}',r'\caption{The same replies scored twice during the first 8B vanilla recall run. '
            r'The strict word-only reward drives learning. The second score also accepts an exact copy of the query '
            r'with its blank correctly filled. Each point covers four updates.}',r'\label{fig:format}',r'\end{figure}'])
    return '\n'.join(out)+'\n'


if __name__=='__main__':(PAPER/'format.tex').write_text(example())
