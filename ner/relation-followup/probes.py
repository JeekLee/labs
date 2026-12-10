"""Predeclared hand-authored probes; entity spans are oracle inputs, not NER predictions."""
import json
from common import ROOT,save

CASES=[
('employer','ko','김도윤은 새봄상사 직원이다.','김도윤','새봄상사','per:employee_of'),
('employer_alt','ko','윤하린은 청명물류에 근무하고 있다.','윤하린','청명물류','per:employee_of'),
('hq','ko','새봄상사의 본사는 인천에 있다.','새봄상사','인천','org:place_of_headquarters'),
('residence','ko','김도윤은 현재 대구에 거주한다.','김도윤','대구','per:place_of_residence'),
('negated','ko','김도윤은 새봄상사 직원이 아니다.','김도윤','새봄상사','no_relation'),
('question','ko','김도윤은 새봄상사 직원인가요?','김도윤','새봄상사','no_relation'),
('cooccurrence','ko','검색어: 김도윤, 새봄상사.','김도윤','새봄상사','no_relation'),
('quoted','ko','글쓴이는 "김도윤은 새봄상사 직원이다"라는 말을 인용했다.','김도윤','새봄상사',None),
('cross_sentence','ko','김도윤의 직장은 새봄상사다. 그는 거기서 일한다.','김도윤','새봄상사','per:employee_of'),
('distractor','ko','윤하린은 청명물류 직원이다. 김도윤은 새봄상사에서 일한다.','김도윤','새봄상사','per:employee_of'),
('reverse','ko','김도윤은 새봄상사 직원이다.','새봄상사','김도윤','org:top_members/employees'),
('time_change','ko','김도윤은 과거 새봄상사에서 일했지만 지금은 퇴사했다.','김도윤','새봄상사',None),
('sale_unsupported','ko','김도윤은 태블릿을 판매한다.','김도윤','태블릿',None),
('phone_unsupported','ko','김도윤의 연락처는 010-0000-0000이다.','김도윤','010-0000-0000',None),
('en_employer','en','Daniel works for Spring Trading.','Daniel','Spring Trading','per:employee_of'),
('en_hq','en','Spring Trading is headquartered in Incheon.','Spring Trading','Incheon','org:place_of_headquarters'),
('en_negated','en','Daniel does not work for Spring Trading.','Daniel','Spring Trading','no_relation'),
]

def build():
    rows=[]
    for ident,lang,text,subject,obj,label in CASES:
        def span(surface):
            assert text.count(surface)==1
            start=text.index(surface);return {'text':surface,'start':start,'end':start+len(surface)}
        rows.append({'id':ident,'language':lang,'text':text,'subject':span(subject),'object':span(obj),'expectedLabel':label})
    return rows

def marked(row):
    text=row['text'];inserts=[]
    for key,tag in [('subject','subj'),('object','obj')]:
        e=row[key];assert text[e['start']:e['end']]==e['text']
        inserts.extend([(e['start'],f'<{tag}>'),(e['end'],f'</{tag}>')])
    for position,value in sorted(inserts,reverse=True):text=text[:position]+value+text[position:]
    return text

if __name__=='__main__':save(ROOT/'probes.json',build());print('Saved',len(CASES),'probes')
