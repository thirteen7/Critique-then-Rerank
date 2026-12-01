"""Auditable clause-level parser and evidence-conditioned costs (no model calls)."""
import re

ENT=re.compile(r'\b(buildings?|houses?|villas?|bungalows?|roads?|streets?|highways?|crossroads?)\b')
ROAD=re.compile(r'^(?:road|street|highway|crossroad)s?$')
ADD=r'built|constructed|added|appears?|appeared|emerged|shows? up|showed up|paved'
REMOVE=r'removed|demolished|destroyed|disappears?|disappeared|vanished'
MODIFY=r'widened|extended|expanded|narrowed|reduced|changed'
VERB=re.compile(r'\b(?:'+ADD+'|'+REMOVE+'|'+MODIFY+r'|replaced by|replaces?|replaced|turned into|turns? into)\b')
CONTEXT=re.compile(r'\b(?:with|along|alongside|beside|near|around|between|behind|in front of|on (?:both|either) sides? of)\b')
GLOBAL_NO=re.compile(r'\b(?:no (?:significant |obvious |visible |new )?(?:changes?|differences?)|nothing (?:has |is )?changed|nothing changes|same as before)\b|\b(?:scene|images?|area)\b.{0,20}\bunchanged\b')

def location(text):
    text=CONTEXT.split(text,maxsplit=1)[0]
    left=bool(re.search(r'\bleft\b',text));right=bool(re.search(r'\bright\b',text))
    top=bool(re.search(r'\b(?:upper|top)\b',text));bottom=bool(re.search(r'\b(?:lower|bottom)\b',text))
    if left and right or top and bottom:return 'all'
    if top and left:return 'top_left'
    if top and right:return 'top_right'
    if bottom and left:return 'bottom_left'
    if bottom and right:return 'bottom_right'
    for flag,name in [(left,'left'),(right,'right'),(top,'top'),(bottom,'bottom')]:
        if flag:return name
    if re.search(r'\b(?:centre|center|middle)\b',text):return 'center'
    return 'all'

def parse(text):
    sentence=re.sub(r'[^a-z ,.;-]',' ',text.lower());sentence=re.sub(r'\s+',' ',sentence).strip()
    claims=set();unknown=False;positive_predicates=0
    for clause in re.split(r'[.;]|\b(?:while|but)\b',sentence):
        verbs=list(VERB.finditer(clause));last=0
        for i,verb in enumerate(verbs):
            prefix=clause[last:verb.start()].strip();end=verbs[i+1].start() if i+1<len(verbs) else len(clause)
            suffix=clause[verb.end():end]
            if last or re.search(r'\bunchanged\b',prefix):prefix=prefix.rsplit(' and ',1)[-1]
            prefix=re.sub(r'^(?:and|along|alongside|beside|near|with)\s+','',prefix)
            subject=CONTEXT.split(prefix,maxsplit=1)[0]
            tail=re.split(r'\b(?:and|while|but)\b',suffix,maxsplit=1)[0]
            neg=bool(re.search(r'\b(?:no|not|never|without)\b',subject))
            action=verb.group();loc=location(subject+' '+tail)
            left=list(ENT.finditer(subject));right=[]
            transitions=action in {'replaced by','turned into','turn into','turns into','replace','replaces','replaced'}
            if transitions:
                # Keep coordinated resulting objects; stop only at a new clause
                # with its own finite predicate, rather than every "and".
                transition_tail=re.split(r'\band\b(?=.{0,35}\b(?:is|are|was|were|has|have)\b)',suffix,maxsplit=1)[0]
                right=list(ENT.finditer(CONTEXT.split(transition_tail,maxsplit=1)[0]))
            if not left and not transitions and re.search(r'\b(?:newly|new)\s*$',subject):
                right=list(ENT.finditer(CONTEXT.split(tail,maxsplit=1)[0]));left=right
            if not neg:
                positive_predicates+=1
                if transitions:
                    passive=action=='replaced by' or 'into' in action
                    for mentions,direction in [(left,'disappear' if passive else 'appear'),(right,'appear' if passive else 'disappear')]:
                        for item in mentions:claims.add(('1' if ROAD.fullmatch(item.group()) else '2',direction,loc))
                    unknown|=not bool(left or right)
                else:
                    direction='appear' if re.fullmatch(ADD,action) else 'disappear' if re.fullmatch(REMOVE,action) else 'change'
                    for item in left:claims.add(('1' if ROAD.fullmatch(item.group()) else '2',direction,loc))
                    unknown|=not bool(left)
            last=verb.end()
    return dict(claims=[dict(category=c,action=a,location=r) for c,a,r in sorted(claims)],
                no_change=bool(GLOBAL_NO.search(sentence)) and positive_predicates==0,
                unknown=unknown,has_change_predicate=positive_predicates>0)

def semantic_cost(text,evidence,weights=None):
    """Unknown evidence abstains; costs cannot infer direction from a union mask."""
    parsed=parse(text);contradictions=[];direction=[];spatial=[]
    for claim in parsed['claims']:
        c=claim['category'];item=evidence.get('categories',{}).get(c,{})
        if item.get('changed_state')==-1:contradictions.append(1.)
        elif item.get('changed_state')==1:contradictions.append(0.)
        if item.get('direction_verified') and claim['action'] in {'appear','disappear'}:
            known=item.get(claim['action']+'_state',0)
            if known:direction.append(float(known==-1))
        if claim['location']!='all' and item.get('spatial_verified'):
            known=item.get('locations',{}).get(claim['location'],0)
            if known:spatial.append(float(known==-1))
    h=max(contradictions,default=0.)
    d=max(direction,default=0.);p=max(spatial,default=0.)
    state=float(parsed['no_change'] and evidence.get('reliable_change',False))
    return dict(object=h,direction=d,location=p,state=state)

def scalar_cost(cost,weights):return sum(cost[k]*weights.get(k,0.) for k in cost)
