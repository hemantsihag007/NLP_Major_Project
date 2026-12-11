import streamlit as s,nltk,math
from engine import *
from src.features import rule_flags,stylometric_features
s.set_page_config(page_title='Review Atlas',layout='wide')
a,v,X,m,metrics=s.cache_resource(train)()
import html,random
s.markdown("""<style>
.stApp{background:#f4f7fb;color:#17233b}
[data-testid="stHeader"]{background:rgba(244,247,251,.9)}
[data-testid="stToolbar"]{right:1rem}
.block-container{max-width:1380px;padding:2rem 2.5rem 4rem}
h1,h2,h3{letter-spacing:-.035em;color:#17233b}
[data-testid="stCaptionContainer"]{color:#69758b}
.hero{position:relative;overflow:hidden;background:radial-gradient(ellipse at 86% 22%,rgba(39,184,164,.28),transparent 28%),linear-gradient(120deg,#111b33 0%,#1b2b4a 62%,#233d58 100%);border:1px solid #293d5d;border-radius:26px;padding:25px 34px 32px;color:#fff;margin:0 0 24px;box-shadow:0 18px 45px rgba(28,45,73,.14)}
.hero:after{content:"";position:absolute;width:280px;height:280px;border:1px solid rgba(135,226,211,.14);border-radius:50%;right:7%;top:-150px;box-shadow:0 0 0 34px rgba(135,226,211,.035),0 0 0 68px rgba(135,226,211,.025);pointer-events:none}
.hero-top{display:flex;align-items:center;justify-content:space-between;gap:12px;position:relative;z-index:1}
.hero-brand{font-size:12px;font-weight:800;letter-spacing:.16em;color:#dce7f3}
.hero-brand span{color:#63ddc5;font-size:19px;vertical-align:-2px;margin-right:8px}
.hero-chip{border:1px solid rgba(121,237,214,.35);background:rgba(121,237,214,.09);color:#9df2df;border-radius:999px;padding:7px 12px;font-size:10px;font-weight:750;letter-spacing:.12em}
.hero-grid{display:grid;grid-template-columns:minmax(0,1fr) 220px;align-items:center;gap:22px;position:relative;z-index:1;margin-top:27px}
.hero-kicker{color:#8edfd1;font-size:11px;font-weight:750;letter-spacing:.17em;text-transform:uppercase;margin:0 0 10px}
.hero h1{color:#fff;font-size:clamp(31px,4.2vw,53px);line-height:1.04;letter-spacing:-.055em;padding:0;margin:0 0 13px}
.hero-copy{color:#c3cedd;font-size:15px;line-height:1.65;max-width:650px;margin:0}
.hero-card{border:1px solid rgba(204,225,236,.18);background:rgba(255,255,255,.055);border-radius:18px;padding:18px 19px;backdrop-filter:blur(8px)}
.hero-card-label{font-size:10px;font-weight:750;letter-spacing:.13em;color:#a6b8ca}
.hero-card-title{font-size:17px;font-weight:750;color:#fff;margin:10px 0 5px}
.hero-card-copy{font-size:12px;line-height:1.55;color:#b9c9d8;margin:0}
.section-heading{font-size:13px;font-weight:750;letter-spacing:.02em;color:#273650;margin:4px 0 2px}
.section-subtitle{font-size:12px;color:#77839a;margin:0 0 10px}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#e4eaf2!important;border-radius:18px!important;background:#fff;box-shadow:0 8px 25px rgba(31,50,78,.035)}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input{border:1px solid #dfe6ef;border-radius:12px;background:#fbfcfe;color:#17233b}
[data-testid="stTextArea"] textarea:focus,[data-testid="stTextInput"] input:focus{border-color:#24a895;box-shadow:0 0 0 3px rgba(36,168,149,.12)}
.stButton button,[data-testid="stDownloadButton"] button{border-radius:10px;border:1px solid #e1e8f0;background:#fff;color:#31415b;font-weight:650;transition:all .16s ease}
.stButton button:hover,[data-testid="stDownloadButton"] button:hover{border-color:#55b9aa;color:#167e73;background:#f2fbf9;transform:translateY(-1px)}
.stButton button[kind="primary"]{background:#168f83;border-color:#168f83;color:#fff;box-shadow:0 5px 13px rgba(22,143,131,.2)}
.stButton button[kind="primary"]:hover{background:#11786e;border-color:#11786e;color:#fff}
[data-testid="stMetric"]{border:1px solid #e4eaf2;border-radius:16px;padding:16px 18px;background:#fff;box-shadow:0 7px 20px rgba(31,50,78,.035);border-top:3px solid #28a997}
[data-testid="stMetricLabel"]{color:#718096;font-size:12px;font-weight:650}
[data-testid="stMetricValue"]{color:#182641;font-weight:750}
[data-testid="stProgress"]>div>div{background:#e5eeeF}
[data-testid="stProgress"] [data-testid="stProgressBar"]{background:linear-gradient(90deg,#35b9a5,#168f83)}
.stTabs [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e4eaf2;padding:0 0 8px;overflow-x:auto}
.stTabs [data-baseweb="tab"]{height:39px;border-radius:10px;padding:0 14px;background:#fff;border:1px solid #e7ecf2;color:#647188;font-size:13px;font-weight:650}
.stTabs [aria-selected="true"]{background:#eaf8f5!important;border-color:#c4e9e1!important;color:#11786e!important}
.stTabs [data-baseweb="tab-highlight"]{display:none}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #e7ecf2;border-radius:12px;overflow:hidden}
[data-testid="stFileUploader"]{border:1px dashed #cbd6e3;border-radius:12px;background:#fbfcfe}
@media(max-width:760px){.block-container{padding:1.25rem 1rem 3rem}.hero{padding:22px 21px 25px;border-radius:20px}.hero-grid{grid-template-columns:1fr;margin-top:22px}.hero-card{display:none}.hero-chip{font-size:9px;padding:6px 9px}.stTabs [data-baseweb="tab"]{padding:0 10px;font-size:12px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important;scroll-behavior:auto!important}}
</style><div class="hero"><div class="hero-top"><div class="hero-brand"><span>◈</span>REVIEW ATLAS &nbsp; / &nbsp; NLP STUDIO</div><div class="hero-chip">RESEARCH DASHBOARD</div></div><div class="hero-grid"><div><p class="hero-kicker">Understand the signals behind every review</p><h1>Look closer.<br>Read between the lines.</h1><p class="hero-copy">Explore language patterns, compare opinions and inspect the evidence behind each model prediction — all in one workspace.</p></div><div class="hero-card"><div class="hero-card-label">YOUR REVIEW WORKSPACE</div><div class="hero-card-title">From text to insight</div><p class="hero-card-copy">Analyze a single review, scan a batch, and explore the NLP tools behind the results.</p></div></div></div>""",unsafe_allow_html=True)
examples={'Mixed opinion':'The battery is good but the screen is terrible. I bought it in Delhi.','Promotional':'AMAZING!!! BEST PRODUCT EVER!!! Highly recommend! Must buy now!','Detailed':'After three weeks the battery lasts about six hours. The cable feels flimsy but the screen is good.','Short':'Works fine','Repeated':'Perfect perfect perfect! Five stars! Five stars!'}
state=s.session_state
state.setdefault('review',next(iter(examples.values())))
state.setdefault('saved',[])
def load_review(t):state.review=t
with s.container(border=True):
 s.markdown('<div class="section-heading">Start with a sample</div><div class="section-subtitle">Choose a review pattern, shuffle for a surprise, or write your own below.</div>',unsafe_allow_html=True)
 samples=list(examples.items())+[('Shuffle',random.choice(list(examples.values())))]
 for start in range(0,len(samples),3):
  for col,(name,val) in zip(s.columns(3),samples[start:start+3]):
   col.button(name,on_click=load_review,args=(val,),use_container_width=True)
 s.markdown('<div class="section-heading">Your review</div><div class="section-subtitle">Paste a product review to explore its language and model signals.</div>',unsafe_allow_html=True)
 t=s.text_area('Review text',key='review',height=108,max_chars=1500)
 left,right=s.columns([1,3])
 if left.button('Analyse & save to history',type='primary',use_container_width=True) and words(t):
  state.saved=list(dict.fromkeys([t]+state.saved))[:100]
  s.toast('Saved in session history')
 right.caption('Results update as you edit. Save keeps a copy in this session’s history.')
w=words(t)
if not w:s.info("Enter an English review or choose a sample.");s.stop()
x=v.transform([t])
sim=(X@x.T).toarray().ravel()
ids=sim.argsort()[::-1][:3]
docs=[a.text[i] for i in ids if sim[i]>0]
def score(t):
 z=v.transform([t])
 return float(m.predict_proba(z)[0,1]) if z.nnz else None
p=score(t)
def verdict(p):return 'Unknown' if p is None else 'Spam-like' if p>=.65 else 'Genuine-like' if p<=.35 else 'Uncertain'
for col,label,value in zip(s.columns(4),['Writing pattern','Spam score','Nearest match','Words'],[verdict(p),'—' if p is None else f'{p:.1%}',f'{sim.max():.1%}',len(w)]):col.metric(label,value)
s.progress(p or 0)
s.caption('Model confidence is based on synthetic training examples. Scores describe writing patterns; they cannot verify authenticity.')
inspect,batch,language_tab,grammar,audit,neural,generation,history=s.tabs(['Overview','Batch scan','Language','Grammar','Models','Neural lab','BLEU & ROUGE','History'])
with history:
 s.caption('Saved reviews last until the session ends. Export before closing.')
 s.download_button('Export history',pd.DataFrame({'text':state.saved,'score':list(map(score,state.saved))}).to_csv(index=False),'history.csv')
 for i,item in enumerate(state.saved):
  c,d,e=s.columns([5,1,1]);c.text(item)
  d.button('Open',key=f'o{i}',on_click=load_review,args=(item,))
  if e.button('Remove',key=f'r{i}'):state.saved.remove(item);s.rerun()
with batch:
 raw=s.text_area('Paste one review per line')
 f=s.file_uploader('Or upload TXT or CSV with a text column',type=['csv','txt'])
 try:
  lines=raw.splitlines() if not f else pd.read_csv(f,nrows=1000).text.dropna().astype(str).tolist() if f.name.lower().endswith('.csv') else f.getvalue().decode('utf-8-sig').splitlines()
  rows=[(b,score(b)) for b in lines[:1000] if b.strip()]
  df=pd.DataFrame([(b,p,verdict(p)) for b,p in rows],columns=['text','score','pattern'])
  query=s.text_input('Search reviews')
  pick=s.selectbox('Filter',['All','Spam-like','Genuine-like','Uncertain','Unknown'])
  df=df[df.text.astype(str).str.contains(query,case=False,regex=False)]
  if pick!='All':df=df[df.pattern==pick]
  s.caption('First 1,000 entries · Click a column to sort')
  s.dataframe(df.sort_values('score',ascending=False),hide_index=True)
  s.download_button('Export filtered CSV',df.to_csv(index=False),'scores.csv')
 except Exception as err:s.warning(f'Check the file format and text column. {err}')
with inspect:
 s.subheader('Inside the review')
 s.caption('Pink increases the spam score. Mint decreases it. Highlighting shows individual words. The model also considers word pairs.')
 threshold=s.slider('Highlight sensitivity',0,100,80)
 weights=dict(zip(v.get_feature_names_out()[x.indices],x.data*m.coef_[0,x.indices]))
 limit=max(map(abs,weights.values()),default=0)*(100-threshold)/100
 def mark(b):
  k=weights.get(b.lower(),0)
  color='#ffced8' if k>0 else '#95edda'
  return f'<span style="background:{color};color:#162139;padding:3px;border-radius:5px">{html.escape(b)}</span>' if abs(k)>limit else html.escape(b)
 s.markdown('<div style="font-size:19px;line-height:2;padding:15px">'+''.join(map(mark,re.findall(r'\w+|\W+',t)))+'</div>',unsafe_allow_html=True)
 flags=rule_flags(t)
 for flag in flags:s.write('**'+flag['title']+'**',flag['detail'])
 with s.expander('Writing signals and copyable report'):
  s.table(pd.Series(stylometric_features(t),name='Value'))
  report=f'{t}\n{verdict(p)} | synthetic model score {p}\n'+str(flags)
  s.code(report,language=None)
  s.download_button('Download report',report,'review.txt')
 s.subheader('What influenced the score?')
 s.caption('Positive weights increase spam log odds. The intercept is also included in the prediction.')
 z=pd.Series(x.data*m.coef_[0,x.indices],index=v.get_feature_names_out()[x.indices])
 if len(z):s.bar_chart(z.loc[z.abs().nlargest(10).index],horizontal=True)
 s.subheader('Aspect sentiment')
 s.caption('Small English opinion dictionary with local negation. One polarity per clause.')
 for c in re.split(r'[.,!?;]|\b(?:but|and|however)\b',t.lower()):
  u=words(c)
  val=sum(((b in 'great good excellent fast love amazing durable'.split())-(b in 'bad terrible poor slow hate broken flimsy'.split()))*(-1 if 'not' in u[max(0,i-2):i] else 1) for i,b in enumerate(u))
  if u:s.write(['Mixed or unknown','Positive','Negative'][int(np.sign(val))], ' · ',c)
 s.subheader('Similar training reviews')
 for i in ids:
  if sim[i]>0:s.write(f'{sim[i]:.2f}  ·  {a.text[i]}')
with language_tab:
 from nltk.stem import PorterStemmer,WordNetLemmatizer
 def lemma(b):
  try:return WordNetLemmatizer().lemmatize(b)
  except LookupError:return 'Install wordnet'
 vocab=Counter(words(' '.join(a.text)))
 def suggest(b):
  if b in vocab:return ''
  return min((k for k in vocab if abs(len(k)-len(b))<=1 and nltk.edit_distance(k,b)==1),key=lambda k:-vocab[k],default='')
 s.table([dict(token=b,stem=PorterStemmer().stem(b),noun_lemma=lemma(b),suggestion=suggest(b),count=w.count(b),tfidf=float(x[0,v.vocabulary_[b]]) if b in v.vocabulary_ else 0) for b in dict.fromkeys(w)])
 s.write('One-hot vectors over this review');s.dataframe(pd.get_dummies(pd.Series(w),dtype=int))
 n=s.slider('Language model order',1,3,2)
 c=s.cache_data(language)(a.text,n)
 h=tuple((['<s>']*n+w)[-(n-1):]) if n>1 else ()
 q=Counter({k[-1]:j for k,j in c.items() if k[:-1]==h})
 den=sum(q.values())+len(vocab)+2
 s.write('Next token · Laplace smoothing · unseen probability',1/den)
 s.table([dict(token=b,observations=j,probability=(j+1)/den) for b,j in q.most_common(8)])
 generated=w[:]
 for step in range(8):
  prefix=tuple((["<s>"]*n+generated)[-(n-1):]) if n>1 else ()
  best=max(((j,k[-1]) for k,j in c.items() if k[:-1]==prefix),default=(0,"</s>"))[1]
  if best=="</s>":break
  generated.append(best)
 s.write("Greedy continuation"," ".join(generated[len(w):]) or "(stop)")
with grammar:
 s.caption('Teaching examples with limited vocabulary and grammar')
 corpus=[[tuple(p.split('/')) for p in line.split()] for line in ['the/D battery/N is/V good/A','a/D screen/N is/V terrible/A','i/P bought/V it/P in/I delhi/N','the/D phone/N works/V','they/P charge/V the/D phone/N','the/D charge/N lasts/V']]
 from nltk.tag.hmm import HiddenMarkovModelTagger
 hmm=HiddenMarkovModelTagger.train(corpus)
 rules=nltk.RegexpTagger([('the$|a$','D'),('is$|bought$|works$|.*ed$','V'),('good$|terrible$','A'),('i$|it$','P'),('in$','I'),('.*','N')])
 s.table([dict(word=b,rule=j,HMM=k) for (b,j),(_,k) in zip(rules.tag(w),hmm.tag(w))])
 s.write('Dictionary entities', {b:k for b,k in dict(delhi='Location',india='Location',amazon='Organisation',apple='Organisation',rahul='Person').items() if b in w})
 if 'charge' in w:s.write('Charge sense scores',{k:len(set(w)&set(j.split())) for k,j in dict(fee='price money bill cost',power='battery phone cable lasts').items()})
 s.write('Simple active roles · subject, action, object',re.findall(r'(\w+) (bought|likes|sold|loves) (?:the |a )?(\w+)',t.lower()))
 g=nltk.PCFG.fromstring("""S -> NP VP [1]
NP -> 'i' [0.3] | 'it' [0.2] | 'the' 'phone' [0.3] | NP PP [0.2]
VP -> 'saw' NP [0.6] | VP PP [0.4]
PP -> 'with' NP [1]""")
 s.write('Attachment ambiguity · compare whether with modifies the action or object')
 u=s.text_input('Restricted PCFG','i saw the phone with it')
 try:
  for tree in nltk.parse.pchart.InsideChartParser(g).parse(words(u)[:12]):s.code(str(tree))
 except ValueError:s.warning('Use the example vocabulary')
with audit:
 s.write('80/20 stratified split after exact deduplication. Shared synthetic templates may inflate scores.')
 s.table(metrics)
 b=s.text_input('Counterfactual review',t.replace('Delhi','London'))
 s.write('Original and edited scores',score(t),score(b))
 s.caption('Check name or location sensitivity. One pair cannot establish group fairness.')
with neural:
 from advanced import show
 s.caption("Advanced models require neural.txt and model downloads.")
 try:show(t,docs,a)
 except Exception as err:s.error(str(err))
with generation:
 from rouge_score.rouge_scorer import RougeScorer
 ref=s.text_input('Human reference','The battery is good')
 hyp=s.text_input('Generated candidate',t)
 s.write('Smoothed sentence BLEU',nltk.translate.bleu_score.sentence_bleu([words(ref)],words(hyp),smoothing_function=nltk.translate.bleu_score.SmoothingFunction().method1))
 s.write({k:j.fmeasure for k,j in RougeScorer(['rouge1','rougeL']).score(ref,hyp).items()})
