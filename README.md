# Review Atlas | CSB306 major project
On Windows with Python 3.11 installed, double-click Start.bat. First launch needs internet. Alternatively follow the manual steps below.

Extract the ZIP. Open this folder in VS Code. Use Python 3.11 and run in Windows Command Prompt.

    py -3.11 -m venv env
    env\Scripts\activate
    python -m pip install -r major.txt
    python -m nltk.downloader wordnet
    python -m streamlit run app.py

Keep the terminal open. All tools share one Streamlit page. Use the tabs below the scores. History lasts for this session. Change theme in Streamlit Settings. The legacy notebook is for reference only. Its exported Flask model is unused.

## Faculty demonstration

Start with “Rahul bought the phone in Delhi. The battery is good but the screen is terrible.” Show different opinions, signed classifier contributions and retrieved examples. Replace battery with batery and open Language lab. Compare n=1 and n=3. Longer context is more specific but sparse. Try “The phone charge lasts” and “The bill includes a charge”. Compare both grammar trees. Change Delhi to London in Model audit.

## Syllabus map and boundaries

* I. Follow word forms, grammar and meaning across tabs. Charge illustrates lexical ambiguity. Attachment changes interpretation. The parser displays alternatives. Context scores support manual resolution.
* II. English regex normalization, Porter stems, noun lemmas, minimum edit distance suggestions, counts, add-one conditional probabilities and greedy continuation.
* III. Small supervised HMM versus regex tags, dictionary NER, restricted PCFG, one-hot, counts, TF-IDF, context overlap and simple active subject/action/object role approximations. These teaching rules are limited. Neural lab adds trained Word2Vec and subword FastText plus downloaded GloVe.
* IV. Compare recurrent cells with final-state versus learned attention pooling. Long slice means at least 20 words, inputs truncated to last 64. Supply labelled sentiment CSV to change tasks. Recurrent models process tokens sequentially and can lose distant context. Marian demonstrates pretrained encoder-decoder translation. Copy output to Generation scores with a human French reference.
* V. Inspect BERT self-attention with learned positions, generate with causal GPT-2 family and use encoder-decoder FLAN-T5. Attention weights are not causal evidence.
* VI. T5 summarizes retrieved reviews (basic RAG). Check claims against displayed evidence. BLEU measures n-gram precision with brevity penalty. ROUGE-L uses ordered subsequence overlap. Neither verifies truth. Compare BERT training modes below with the same spam split.
* Beyond syllabus. Clause opinion rules, cosine duplicate screening, batch export, paired sensitivity checks and signed logistic contributions. Only TF-IDF logistic regression drives the new score. Other modules are separate experiments.

## Optional advanced setup

    python -m pip install -r neural.txt
    python -m streamlit run app.py

Allow internet, disk and memory for model downloads. Select one experiment at a time. For separate one-epoch training runs use:

    python adapt.py full
    python adapt.py lora
    python -m pip install bitsandbytes
    python adapt.py qlora

Full updates BERT weights. LoRA trains low-rank updates and classification head. QLoRA uses a frozen four-bit base and requires compatible CUDA hardware here. Saved adapters need their base model. These experiments do not replace the dashboard classifier.

## Evaluation and ethics

Both baselines reached 1.00 F1 on supplied synthetic data. Exact deduplication cannot remove template overlap. Before real use collect consented independent labels, hold out product/template groups, compare subgroup false positives and allow human appeals. Avoid personal data. Never penalize authors automatically. No neural results are claimed. Translation uses pretrained inference, roles and entities are restricted rules and semantic ambiguity needs human interpretation. No independent sentiment corpus is bundled.
