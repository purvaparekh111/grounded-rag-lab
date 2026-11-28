import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from app.generation import model_answer
from app.main import create_app
from app.retrieval import Passage, Match, chunk_text, retrieve
from app.store import DocumentStore


class RetrievalTests(unittest.TestCase):
    def test_retrieves_relevant_passage_and_abstains_without_overlap(self):
        passages = [Passage('a','Workflow','workflow.md',1,0,'Explicit approval is required before creating a scenario.'), Passage('b','Indexing','indexing.md',1,0,'Document versions are tracked during ingestion.')]
        self.assertEqual(retrieve(passages,'scenario approval')[0].passage.document_id,'a')
        self.assertEqual(retrieve(passages,'volcano astronomy'),[])
        self.assertEqual(retrieve(passages,'the and is'),[])

    def test_semantic_component_can_retrieve_without_keyword_overlap(self):
        passages=[Passage('a','Policy','policy.md',1,0,'Consent is mandatory.'),Passage('b','Finance','finance.md',1,0,'Invoices are paid monthly.')]
        vectors=lambda texts:[[1.,0.],[1.,0.],[0.,1.]]
        self.assertEqual(retrieve(passages,'permission',embedder=vectors)[0].passage.document_id,'a')

    def test_chunks_are_bounded_and_preserve_ends(self):
        text=' '.join('word'+str(i) for i in range(200))
        pieces=chunk_text(text,size=150,overlap=20)
        self.assertTrue(all(0<len(piece)<=150 for piece in pieces))
        self.assertTrue(pieces[0].startswith('word0'))
        self.assertTrue(pieces[-1].endswith('word199'))
        self.assertTrue(set(text.split()).issubset(set(' '.join(pieces).split())))
        with self.assertRaises(ValueError):chunk_text(text,size=100,overlap=100)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=DocumentStore(str(Path(self.temp.name)/'test.db'))
    def tearDown(self):self.temp.cleanup()

    def test_updates_remove_stale_chunks_and_deduplicate_identical_content(self):
        first=self.store.put('policy','Policy','policy.md','The old approval workflow requires a paper form.')
        same=self.store.put('policy','Policy','policy.md','The old approval workflow requires a paper form.')
        updated=self.store.put('policy','Policy','policy.md','The current approval workflow requires digital consent.')
        self.assertEqual(first['version'],1);self.assertFalse(same['changed']);self.assertEqual(updated['version'],2)
        passages=self.store.passages()
        self.assertTrue(all(p.version==2 for p in passages));self.assertNotIn('paper form',' '.join(p.text for p in passages))

    def test_delete_removes_document_and_its_chunks(self):
        self.store.put('a','Title','a.md','Some actual document content.')
        self.assertTrue(self.store.delete('a'));self.assertEqual(self.store.passages(),[]);self.assertFalse(self.store.delete('a'))


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{'RAG_WRITE_TOKEN':'unit-test-token','LLM_API_KEY':'','LLM_API_BASE':'','LLM_MODEL':'','RAG_RETRIEVER':'bm25'})
        self.env.start();self.client=TestClient(create_app(str(Path(self.temp.name)/'api.db')))
    def tearDown(self):self.client.close();self.env.stop();self.temp.cleanup()

    def test_query_returns_traceable_sources(self):
        response=self.client.post('/query',json={'question':'What approval is required before creating a scenario?'})
        self.assertEqual(response.status_code,200)
        payload=response.json();self.assertEqual(payload['mode'],'extractive');self.assertTrue(payload['sources'])
        self.assertEqual(payload['sources'][0]['document_id'],'approval');self.assertEqual(payload['sources'][0]['version'],1)

    def test_unknown_question_abstains(self):
        payload=self.client.post('/query',json={'question':'volcano astronomy'}).json()
        self.assertEqual(payload['mode'],'abstained');self.assertEqual(payload['sources'],[])

    def test_invalid_model_output_falls_back_to_source_excerpts(self):
        with patch.dict(os.environ,{'LLM_API_KEY':'unit-test-key','LLM_API_BASE':'https://example.test/v1','LLM_MODEL':'test-model'}):
            with patch('app.main.model_answer',side_effect=ValueError('Invalid citations')):
                payload=self.client.post('/query',json={'question':'scenario approval'}).json()
        self.assertEqual(payload['mode'],'extractive')
        self.assertTrue(payload['warnings'])
        self.assertTrue(payload['sources'])

    def test_writes_require_token_and_reject_blank_content(self):
        doc={'id':'custom','title':'Policy','source':'custom.md','text':'A custom approval policy.'}
        self.assertEqual(self.client.post('/documents',json=doc).status_code,401)
        self.assertEqual(self.client.post('/documents',json=doc,headers={'Authorization':'Bearer unit-test-token'}).status_code,200)
        doc['text']='   '
        self.assertEqual(self.client.post('/documents',json=doc,headers={'Authorization':'Bearer unit-test-token'}).status_code,422)

    def test_empty_questions_and_unbounded_limits_are_rejected(self):
        self.assertEqual(self.client.post('/query',json={'question':''}).status_code,422)
        self.assertEqual(self.client.post('/query',json={'question':'approval','top_k':100}).status_code,422)

    def test_missing_write_configuration_disables_writes(self):
        with patch.dict(os.environ,{'RAG_WRITE_TOKEN':''}):
            self.assertEqual(self.client.delete('/documents/approval').status_code,503)

    def test_web_ui_is_served(self):
        response=self.client.get('/')
        self.assertEqual(response.status_code,200);self.assertIn('Grounded RAG Lab',response.text)


class ModelAdapterTests(unittest.TestCase):
    def test_accepts_valid_citations_and_rejects_invalid_sources(self):
        matches=[Match(Passage('a','Approval','a.md',1,0,'Approval is required.'),.9)]
        def transport_for(payload):
            return httpx.MockTransport(lambda request:httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(payload)}}]}))
        answer,citations=model_answer('approval',matches,'https://example.test/v1','test-key','test-model',transport=transport_for({'answer':'Approval is required.','citations':[1]}))
        self.assertEqual(citations,[1]);self.assertIn('Approval',answer)
        for invalid in [0,2,True,'1']:
            with self.assertRaises(ValueError):model_answer('approval',matches,'https://example.test/v1','test-key','test-model',transport=transport_for({'answer':'An answer','citations':[invalid]}))


if __name__=='__main__':unittest.main()
