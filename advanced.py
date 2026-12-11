from engine import *
import streamlit as s
def show(t,docs,a):
 mode=s.selectbox('Optional local experiments',['Word2Vec','FastText','GloVe','RNN / LSTM / GRU','BERT attention','GPT continuation','T5 retrieval answer','English to French'])
 s.caption('Install neural.txt first. Pretrained models require downloads. Generated text may invent details.')
 b=s.text_input('Embedding query','battery')
 if mode.startswith("RNN"):s.file_uploader("Optional sentiment CSV (text,label with negative=0 positive=1). Default task is spam.",type="csv",key="sentiment_file")
 if not s.button('Run experiment'):return
 if mode in ['Word2Vec','FastText','GloVe']:
  import gensim.downloader as api
  from gensim.models import Word2Vec,FastText
  kv=api.load('glove-wiki-gigaword-50') if mode=='GloVe' else (Word2Vec if mode=='Word2Vec' else FastText)(list(map(words,a.text)),vector_size=48,min_count=1,epochs=8).wv
  if b in kv:s.table(kv.most_similar(b))
  else:s.warning('Unknown word')
  return
 if mode.startswith('RNN'):
  recurrent();return
 from transformers import pipeline,AutoTokenizer,AutoModel
 if mode.startswith('BERT'):
  name='google-bert/bert-base-uncased'
  tok=AutoTokenizer.from_pretrained(name)
  model=AutoModel.from_pretrained(name,attn_implementation='eager')
  z=tok(t,return_tensors='pt',truncation=True,max_length=40)
  labels=[str(i)+' '+b for i,b in enumerate(tok.convert_ids_to_tokens(z.input_ids[0]))]
  s.write('First layer, first self-attention head. Rows attend to columns. Learned position vectors enter before attention.')
  s.dataframe(pd.DataFrame(model(**z,output_attentions=True).attentions[0][0,0].detach().numpy(),index=labels,columns=labels).style.background_gradient(cmap='Blues',axis=None))
 elif mode.startswith('GPT'):s.write(pipeline('text-generation',model='distilgpt2')(t,max_new_tokens=32))
 elif mode.startswith('T5'):
  if not docs:s.warning('No matching evidence');return
  s.write(docs)
  s.write(pipeline('text2text-generation',model='google/flan-t5-small')('Summarize product issues in these similar reviews. Do not judge authenticity. Query: '+t+' Evidence: '+' '.join(docs),max_new_tokens=64))
 else:s.write(pipeline('translation_en_to_fr',model='Helsinki-NLP/opus-mt-en-fr')(t))
def recurrent():
 import torch as T
 from torch import nn
 T.manual_seed(42);T.set_num_threads(2)
 a,b=data()
 file=s.session_state.get("sentiment_file")
 if file is not None:
  import io
  d=pd.read_csv(io.BytesIO(file.getvalue())).drop_duplicates("text")
  a,b=train_test_split(d,test_size=.2,random_state=42,stratify=d.label)
 vocab={k:i+1 for i,k in enumerate(set(words(' '.join(a.text))))}
 def encode(t):return ([0]*64+[vocab.get(k,0) for k in words(t)])[-64:]
 X=T.tensor(list(map(encode,a.text)));Y=T.tensor(a.label.values,dtype=T.long)
 Z=T.tensor(list(map(encode,b.text)))
 for cell in [nn.RNN,nn.LSTM,nn.GRU]:
  for attention in [False,True]:
   net=nn.ModuleList([nn.Embedding(len(vocab)+1,24,padding_idx=0),cell(24,24,batch_first=True),nn.Linear(24,1),nn.Linear(24,2)])
   def forward(x):
    h=net[1](net[0](x))[0]
    weights=net[2](h).masked_fill((x==0).unsqueeze(-1),-1e8).softmax(1)
    return net[3]((weights*h).sum(1) if attention else h[:,-1])
   opt=T.optim.Adam(net.parameters(),lr=.005)
   for epoch in range(2):
    for i in T.randperm(len(X)).split(64):
     opt.zero_grad();nn.functional.cross_entropy(forward(X[i]),Y[i]).backward();opt.step()
   with T.no_grad():ok=forward(Z).argmax(1).numpy()==b.label.values
   long=b.text.map(lambda t:len(words(t))>=20).values
   s.write(cell.__name__,dict(attention=attention,accuracy=float(ok.mean()),long_count=int(long.sum()),long_accuracy=float(ok[long].mean()) if long.any() else None))
