"""Regression coverage includes the actual installed tokenizer API contract."""
import unittest
from serve_local_qwen_v4 import chat_token_ids
from test_serve_local_qwen import LocalBackendContract


class TemplateReturnContract(unittest.TestCase):
    def test_requests_one_dimensional_ids(self):
        class Fake:
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=False)
                return [1, 2, 3]
        self.assertEqual(chat_token_ids(Fake(), []), [1, 2, 3])

    def test_unexpected_return_shape_rejected(self):
        class Fake:
            def apply_chat_template(self, messages, **kwargs):
                return {'input_ids': [1, 2, 3]}
        with self.assertRaises(TypeError):
            chat_token_ids(Fake(), [])

    def test_real_installed_tokenizer_matches_encoding(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('data/models/Qwen2.5-7B-Instruct', local_files_only=True)
        messages = [{'role':'user','content':'Return exactly ["C01","C02"].'}]
        ids = chat_token_ids(tokenizer, messages)
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
        self.assertEqual(ids, encoded['input_ids'])
        self.assertGreater(len(ids), 10)


if __name__ == '__main__':
    unittest.main()
