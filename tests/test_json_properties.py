import json
import random
import unittest

from benchmark_gateway_v02 import json_object


class JsonProperties(unittest.TestCase):
    def test_seeded_unicode_roundtrip_and_no_unpaired_surrogates(self):
        rnd = random.Random(172026)
        scalars = ["a", "é", "临", "\U0001f9ec", "\n", "\t", '"', "\\"]
        for _ in range(200):
            value = "".join(rnd.choices(scalars, k=rnd.randrange(1, 20)))
            obj = {"value": value}
            escaped, literal = (
                json.dumps(obj, ensure_ascii=style).encode("utf8") for style in (True, False)
            )
            self.assertEqual(json_object(escaped), obj)
            self.assertEqual(json_object(literal), obj)
            single_surrogate = chr(rnd.randrange(0xD800, 0xE000))
            with self.assertRaises(UnicodeError):
                json_object(json.dumps({"value": value + single_surrogate}).encode("ascii"))
