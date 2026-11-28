"""Small, authored fixture evaluation; not a production quality benchmark."""
import argparse
import json
from pathlib import Path
from .main import SAMPLE_DOCUMENTS
from .retrieval import Passage, retrieve


def evaluate(cases, passages, retriever=retrieve, **kwargs):
    rows = []
    for case in cases:
        matches = retriever(passages, case['question'], limit=3, **kwargs)
        ids = list(dict.fromkeys(m.passage.document_id for m in matches))
        expected = case['expected_document']
        rank = ids.index(expected) + 1 if expected in ids else None
        rows.append({'id':case['id'], 'question':case['question'], 'expected_document':expected,
                     'retrieved_documents':ids, 'reciprocal_rank':1/rank if rank else 0,
                     'abstained':not bool(matches)})
    answerable = [r for r in rows if r['expected_document'] is not None]
    unknown = [r for r in rows if r['expected_document'] is None]
    metrics = {
        'cases':len(rows), 'answerable':len(answerable), 'unanswerable':len(unknown),
        'recall_at_3':sum(r['expected_document'] in r['retrieved_documents'] for r in answerable)/len(answerable),
        'mrr_at_3':sum(r['reciprocal_rank'] for r in answerable)/len(answerable),
        'unanswerable_abstention_rate':sum(r['abstained'] for r in unknown)/len(unknown),
        'answerable_false_abstention_rate':sum(r['abstained'] for r in answerable)/len(answerable),
        'answerability_accuracy':sum(r['abstained']==(r['expected_document'] is None) for r in rows)/len(rows)
    }
    return {'metrics':metrics,'results':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions',type=Path,default=Path('eval/questions.jsonl'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--mode',choices=['bm25','hybrid'],default='bm25')
    parser.add_argument('--model',help='Local SentenceTransformers model path; required for hybrid')
    args=parser.parse_args()
    cases=[json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    passages=[Passage(doc_id,title,source,1,0,text) for doc_id,title,source,text in SAMPLE_DOCUMENTS]
    kwargs={}
    if args.mode=='hybrid':
        if not args.model:parser.error('--mode hybrid requires --model pointing to locally available model weights')
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(args.model,local_files_only=True)
        kwargs['embedder']=lambda texts:model.encode(texts,normalize_embeddings=True).tolist()
    report=evaluate(cases,passages,**kwargs)
    report['mode']=args.mode
    report['scope']='30 hand-authored cases over three fictional documents. Development fixtures, not held-out data; no semantic faithfulness or generalization claim.'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['metrics'],indent=2))


if __name__=='__main__':main()
