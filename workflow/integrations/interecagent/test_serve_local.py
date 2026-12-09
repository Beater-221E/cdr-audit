import unittest
from serve_local import MODEL, split_stop, validate


class LocalServiceContracts(unittest.TestCase):
    def base(self):
        return {"model": MODEL, "messages": [{"role": "user", "content": "test"}], "max_tokens": 16}

    def test_original_sampling_and_stop_are_preserved(self):
        for temperature in (0, 1):
            request = dict(self.base(), temperature=temperature, stop=["Observation:", "observation"])
            _, cap, actual, stops, seed, top_p = validate(request)
            self.assertEqual((cap, actual, stops, seed, top_p), (16, temperature, request["stop"], 0, 1))

    def test_bad_parameters_are_rejected(self):
        for fields in ({"temperature": float("nan")}, {"stop": ""}, {"stop": [""]},
                       {"stream": True}, {"unknown_option": True}, {"max_tokens": True},
                       {"top_p": 0}, {"temperature": -1}, {"seed": -1}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(dict(self.base(), **fields))

    def test_first_observed_string_match(self):
        self.assertEqual(split_stop("A observation B Observation: C", ["Observation:", "observation"]), ("A ", "observation"))
        self.assertEqual(split_stop("A Observ", ["Observation:"]), ("A Observ", None))
        self.assertEqual(split_stop("A Observation:", ["Observation:"]), ("A ", "Observation:"))


if __name__ == "__main__":
    unittest.main()
