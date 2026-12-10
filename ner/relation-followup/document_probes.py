"""Short-document probes whose target evidence crosses sentence boundaries."""
CASES=[
('doc_employer','김도윤이 새 직원으로 소개됐다. 그는 새봄상사에서 근무한다.','김도윤','새봄상사','per:employee_of'),
('doc_hq','새봄상사가 사업장을 공개했다. 이 회사의 본사는 인천에 있다.','새봄상사','인천','org:place_of_headquarters'),
('doc_residence','김도윤의 거주지가 확인됐다. 그는 대구에 산다.','김도윤','대구','per:place_of_residence'),
('doc_negated','김도윤이 지원자로 등장했다. 그는 새봄상사 직원이 아니다.','김도윤','새봄상사','no_relation'),
('doc_other_person','김도윤이 인사했다. 윤하린은 새봄상사 직원이다.','김도윤','새봄상사','no_relation'),
]

def build():
    rows=[]
    for ident,text,subject,obj,label in CASES:
        def span(s):
            start=text.index(s);return dict(text=s,start=start,end=start+len(s))
        rows.append(dict(id=ident,language='ko',text=text,subject=span(subject),object=span(obj),expectedLabel=label))
    return rows
