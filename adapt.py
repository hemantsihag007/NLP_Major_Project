"""Train a BERT review classifier. Optional low-rank adapters."""
import sys,torch as T
from transformers import AutoTokenizer,AutoModelForSequenceClassification,BitsAndBytesConfig
from engine import data
mode=sys.argv[1]
assert mode in ['full','lora','qlora']
name='google-bert/bert-base-uncased'
tok=AutoTokenizer.from_pretrained(name)
device='cuda' if T.cuda.is_available() else 'cpu'
args={}
if mode=='qlora':
 assert device=='cuda','Use a compatible CUDA GPU'
 args=dict(device_map={'':0},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True))
m=AutoModelForSequenceClassification.from_pretrained(name,**args)
if not args:m.to(device)
if mode!='full':
 from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
 if args:m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=False)
 m=get_peft_model(m,LoraConfig(task_type='SEQ_CLS',target_modules=['query','value'],r=8,lora_alpha=16,modules_to_save=['classifier']))
 m.print_trainable_parameters()
a,b=data()
opt=T.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=2e-5 if mode=='full' else .0002)
def batches(d):
 for i in range(0,len(d),8):
  g=d.iloc[i:i+8]
  yield tok(g.text.tolist(),padding=True,truncation=True,max_length=96,return_tensors='pt').to(device),T.tensor(g.label.tolist(),device=device)
m.train()
for x,y in batches(a.sample(frac=1,random_state=42)):
 opt.zero_grad();m(**x,labels=y).loss.backward();opt.step()
m.eval()
with T.no_grad():print('Held-out accuracy',sum(int((m(**x).logits.argmax(1)==y).sum()) for x,y in batches(b))/len(b))
m.save_pretrained('bert-'+mode);tok.save_pretrained('bert-'+mode)
