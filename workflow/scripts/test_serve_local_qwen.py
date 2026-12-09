import unittest

from serve_local_qwen import MODEL, count_output, validate_payload


class LocalBackendContract(unittest.TestCase):
    def payload(self):
        return dict(model=MODEL, messages=[dict(role='user', content='Hello')],
                    max_tokens=128, temperature=0, stream=False,
                    chat_template_kwargs={'enable_thinking': False})

    def test_frozen_compatible_request(self):
        messages, cap = validate_payload(self.payload())
        self.assertEqual(cap, 128)
        self.assertEqual(messages[0]['content'], 'Hello')

    def test_external_model_rejected(self):
        body = self.payload()
        body['model'] = 'api-glm-5.3'
        with self.assertRaises(ValueError):
            validate_payload(body)

    def test_non_greedy_options_rejected(self):
        for field, value in [('temperature', 0.5), ('stream', True), ('top_p', 0.9),
                             ('chat_template_kwargs', {'enable_thinking': True})]:
            body = self.payload()
            body[field] = value
            with self.assertRaises(ValueError):
                validate_payload(body)

    def test_eos_counted_padding_excluded(self):
        self.assertEqual(count_output([4, 5, 8, 9, 9], {8}, 9), ([4, 5, 8], 'stop'))
        self.assertEqual(count_output([4, 5, 9, 9], {8, 9}, 9), ([4, 5, 9], 'stop'))

    def test_cap_without_eos_counted(self):
        self.assertEqual(count_output([4, 5, 6], {8}, 9), ([4, 5, 6], 'length'))

    def test_nonpadding_after_eos_rejected(self):
        with self.assertRaises(ValueError):
            count_output([4, 8, 5], {8}, 9)


if __name__ == '__main__':
    unittest.main()
