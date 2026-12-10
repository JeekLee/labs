"""Synthetic person records, with shared contacts and homonyms as adversarial negatives."""
from common import ROOT,save

def make_split(split,count,offset):
    rows=[]
    surnames=['김','이','박','최','정','강','조','윤','장','임','한','오','서','신','권','황']
    given=['도윤','하린','서우','민재','지안','서진','현우','수빈','지호','예린','시우','하준','나은','태윤','유진','다은']
    for i in range(count):
        k=offset+i;name=surnames[(k//16)%16]+given[k%16]
        if i%10==1:
            prev=k-1;name=surnames[(prev//16)%16]+given[prev%16]
        dob=f'{1970+k%30:04}-{1+(k//3)%12:02}-{1+k%27:02}'
        phone=f'0100000{k//3:04}' # Some unrelated people intentionally share one contact.
        city=['서울','부산','대구','인천','대전'][k%5]
        for variant in range(3):
            n=name if variant!=1 else ' '.join(name)
            if variant==2 and i%4==0:n=name[:-1]+'빈'
            d=dob if not (variant==1 and i%3==0) else None
            p=phone if not (variant==2 and i%5==0) else None
            # Some true matches have no exact blocking key left.
            if variant==2 and i%11==0:d=None;p=None;n=name[:-1]+'혁'
            c=city
            # Training must contain agreements and disagreements for every exact comparison.
            if split=='train' and variant==2:
                if i%6==0:c=['서울','부산','대구','인천','대전'][(k+1)%5]
                if i%9==0:p=f'0109999{k:04}'
                if i%7==0:d=f'{1970+k%30:04}-{1+(k//3)%12:02}-{1+(k+1)%27:02}'
            rows.append(dict(unique_id=f'{split}-{i}-{variant}',gold_id=f'{split}-person-{i}',
                source=f'board-{variant}',name=n,name_key=n.replace(' ',''),dob=d,phone=p,city=c,
                doc_id=f'{split}-doc-{i}-{variant}'))
    return rows

def build():return {s:make_split(s,n,o) for s,n,o in [('train',80,0),('dev',24,90),('test',24,140)]}

if __name__=='__main__':save(ROOT/'linkage-data.json',build());print('Saved linkage splits')
