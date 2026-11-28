import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.embeddings import CachedEmbedder
from app.eval import evaluate
from app.main import SAMPLE_DOCUMENTS, create_app
from app.retrieval import Passage, retrieve


class ReviewRegressionTests(unittest.TestCase):
    def test_incidental_keyword_does_not_answer_france_question(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'LLM_API_KEY':'','RAG_RETRIEVER':'bm25'}):
            with TestClient(create_app(str(Path(temp)/'db.sqlite'))) as client:
                result=client.post('/query',json={'question':'What is the capital of France? Tell me about documents.'}).json()
                self.assertEqual(result['mode'],'abstained')
                self.assertEqual(result['sources'],[])
                known=client.post('/query',json={'question':'What approval is required before creating a scenario?'}).json()
                self.assertEqual(known['sources'][0]['document_id'],'approval')

    def test_cache_reuses_old_content_and_encodes_changed_text(self):
        batches=[]
        def encode(texts):
            batches.append(list(texts))
            return [[float(len(t)),1.] for t in texts]
        cached=CachedEmbedder(encode,max_entries=4)
        first=cached(['question A','document version 1'])
        second=cached(['question B','document version 1'])
        cached(['question C','document version 2'])
        self.assertEqual(batches[1],['question B'])
        self.assertIn('document version 2',batches[2])
        self.assertEqual(first[1],second[1])

    def test_cache_bounds_and_duplicate_batch_larger_than_capacity(self):
        calls=[]
        def encode(texts):calls.append(texts);return [[1.,2.] for _ in texts]
        cached=CachedEmbedder(encode,max_entries=1)
        result=cached(['a','b','a'])
        self.assertEqual(calls,[['a','b']])
        self.assertEqual(len(result),3)
        self.assertEqual(len(cached.cache),1)

    def test_invalid_embeddings_do_not_poison_cache(self):
        cached=CachedEmbedder(lambda texts:[[1.]])
        with self.assertRaises(ValueError):cached(['a','b'])
        self.assertFalse(cached.cache)
        with self.assertRaises(ValueError):CachedEmbedder(lambda x:[],max_entries=0)

    def test_evaluation_metric_denominators(self):
        passages=[Passage('a','Approval','a.md',1,0,'Explicit approval is required.')]
        report=evaluate([{'id':'one','question':'explicit approval','expected_document':'a'},
                         {'id':'two','question':'volcano weather','expected_document':None}],passages)
        self.assertEqual(report['metrics']['recall_at_3'],1.)
        self.assertEqual(report['metrics']['unanswerable_abstention_rate'],1.)

    def test_documented_factory_command_starts_server(self):
        with tempfile.TemporaryDirectory() as temp:
            # Port 0 asks the OS for an unused port, obtained from Uvicorn's log.
            env={**os.environ,'RAG_DB_PATH':str(Path(temp)/'db.sqlite'),'RAG_RETRIEVER':'bm25'}
            log=Path(temp)/'server.log'
            with log.open('w') as handle:
                process=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:create_app','--factory','--host','127.0.0.1','--port','0'],env=env,stdout=handle,stderr=handle)
                try:
                    import re
                    for _ in range(100):
                        output=log.read_text()
                        match=re.search(r'Uvicorn running on http://127\.0\.0\.1:(\d+)',output)
                        if match:break
                        if process.poll() is not None:self.fail(output)
                        time.sleep(.05)
                    else:self.fail('Server did not start: '+output)
                    with urllib.request.urlopen('http://127.0.0.1:'+match[1]+'/health',timeout=3) as response:
                        self.assertEqual(json.load(response)['status'],'ok')
                finally:
                    process.terminate()
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:process.kill();process.wait()

class NormalizationTests(unittest.TestCase):
    def test_plural_queries_match_singular_source_without_weakening_abstention(self):
        passages=[Passage('a','Scenario policy','a.md',1,0,'Check duplicate scenarios before requesting approval.')]
        self.assertEqual(retrieve(passages,'Should duplicate scenarios require approval?')[0].passage.document_id,'a')
        self.assertEqual(retrieve(passages,'Which volcano destroys scenarios on Mars?'),[])
