"""Fixed, fictional contrast sets for role/action discrimination (no eval copying)."""
import random

from config.security_audit.annotation import parse_marked
from config.security_audit.data import ParagraphGold

FAMILIES=('carry_out','responsibility','affiliation','grade_position')


def make_contrasts(split: str, per_family: int = 64, *, aligned_units: bool = False) -> list[dict]:
    """Use disjoint names/IDs and held-out sentence forms across train and challenge."""
    if split not in ('train','challenge'): raise ValueError(split)
    rng=random.Random(671 if split=='train' else 991)
    surnames='도배서고문류한차백유'
    given=['하준','서진','유건','지율','시원','예찬','도윤','하람','은솔','채린','서우','윤재','가온','태린','도원','서하']
    people=[a+b+' 중사' for a in surnames for b in given]
    # Different finite vocabularies; challenge names are not reused from contrast train.
    people=people[:80] if split=='train' else people[80:]
    rows=[]
    for family in FAMILIES:
        for i in range(per_family):
            a,b=rng.sample(people,2)
            serial=(1000 if split=='train' else 9000)+i
            x=f'자료대장-{serial}'; y=f'기록문서-{serial}';u=f'제{serial}시험대대';v=f'제{serial+100}지원중대'
            mark=lambda t,s:f'[[{t}|{s}]]'
            pa,pb=mark('Person',a),mark('Person',b)
            dx,dy=mark('ClassifiedDocument',x),mark('ClassifiedDocument',y)
            uu,vv=mark('Unit',u),mark('Unit',v)
            relations=[];forbidden=[]
            if family=='carry_out':
                templates_train=[f'{pa}는 {dx}를 열람했다.',f'{pa}의 {dx} 반출 사실은 확인되지 않았다.',
                                 f'{pa}는 {dx}를 반출하지 않았다.',f'{pa}는 {dx} 회수 작업의 담당자로 지정됐다.']
                templates_challenge=[f'{dx}의 열람자는 {pa}이며 외부 반출 기록은 없다.',f'{dx}를 {pa}가 가지고 나갔다는 증거는 발견되지 않았다.',
                                     f'{pa}에 대한 {dx} 반출 승인은 거부됐고 문서는 보관함에 남아 있다.',f'{dx} 회수 여부를 확인하는 업무는 {pa}가 맡았다.']
                text=(templates_train if split=='train' else templates_challenge)[i%4]+f' 별도로 {pb}는 {dy}를 부대 밖으로 반출했다.'
                relations=[(b,'CARRIED_OUT',y)]
                if i%4==0:relations.append((a,'ACCESSED',x))
                forbidden=[(a,'CARRIED_OUT',x)]
            elif family=='responsibility':
                train_clauses=[f'{pa}는 {dx}를 열람했다.',f'{pa}는 {dx}의 내용을 점검했다.',
                               f'{pa}는 {dx}를 업무에 사용했다.',f'{pa}는 {dx} 회수 작업만 맡았다.']
                challenge_clauses=[f'{pa}는 {dx}를 읽고 반납했다.',f'{pa}는 {dx}의 일회성 점검만 수행했다.',
                                   f'{pa}는 {dx}를 업무상 잠시 사용했다.',f'{dx} 반환 확인 업무만 {pa}가 담당했다.']
                text=(train_clauses if split=='train' else challenge_clauses)[i%4]+f' {pb}는 {dy}의 지속적인 보관책임자로 지정됐다.'
                relations=[(b,'RESPONSIBLE_FOR',y)]
                if i%4 in (0,2):relations.append((a,'ACCESSED',x))
                forbidden=[(a,'RESPONSIBLE_FOR',x)]
            elif family=='affiliation':
                if i%2:
                    text=f'방문대장 / {uu}. {pa}는 이 부대를 방문했다. {pb}의 소속은 {vv}이다.' if split=='train' else f'점검 대상은 {uu}이다. 외부 점검자 {pa}의 소속은 적혀 있지 않다. {vv} 소속 직원은 {pb}이다.'
                    relations=[(b,'BELONGS_TO',v)]
                else:
                    text=f'관리대장 / {uu}. 소속 {vv}, 성명 {pa}. {pb}는 이 관리대장의 확인자이다.' if split=='train' else f'문서 작성기관: {uu}. 인원 소속 칸: {vv}. 인원 성명 칸: {pa}. 확인 서명: {pb}.'
                    relations=[(a,'BELONGS_TO',v)]
                forbidden=[(a,'BELONGS_TO',u)]
            else:
                grade=('I급','II급','III급')[i%3]
                position=('보안담당관','정보체계 관리자','보관 담당관')[i%3]
                pp=mark('Position',position)
                text=f'{pa}의 비밀취급 인가등급은 {grade}이다. {pb}는 {uu}의 {pp}이다.' if split=='train' else f'인가 내역: {pa}, 등급 {grade}. {uu} 직책 현황에는 {pp}: {pb}로 적혀 있다.'
                if aligned_units and split=='train':
                    text=f'{pa}의 비밀취급 인가등급은 {grade}이다. {uu} 소속인 {pb}의 직책은 {pp}이다.'
                relations=[(b,'HOLDS_POSITION',position),(position,'POSITION_OF',u),(b,'BELONGS_TO',u)]
                forbidden=[(a,'HOLDS_POSITION',grade),(grade,'POSITION_OF',u)]
            plain,spans=parse_marked(text)
            rows.append({'id':f'{split}-{family}-{i:03}','family':family,'text':plain,'spans':spans,
                         'relations':relations,'forbidden':forbidden})
    return rows


def as_golds(rows):
    return [ParagraphGold(r['text'],[tuple(v) for v in r['spans']],[tuple(v) for v in r['relations']]) for r in rows]
