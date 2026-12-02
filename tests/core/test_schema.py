import unittest
from src.core.schema import ADASPrediction

class TestSchemaValidation(unittest.TestCase):
    def test_robust_validation(self):
        # JSON output containing typical LLM variations (list for step2_check, 'element' instead of 'class_name')
        raw_json = """
        {
          "step1_scan": "The view shows a paved surface with white lane markings forming an open junction ahead.",
          "step2_check": ["INTERSECTION: YES - Lane boundaries break to form an open junction."],
          "detected_elements": [
            {
              "element": "traffic light",
              "confidence": 0.72
            }
          ],
          "recommended_state": "INTERSECTION",
          "confidence": 0.95
        }
        """
        
        prediction = ADASPrediction.model_validate_json(raw_json)
        
        # Verify lists were coerced to string
        self.assertEqual(
            prediction.step2_check, 
            "INTERSECTION: YES - Lane boundaries break to form an open junction."
        )
        
        # Verify 'element' was mapped to 'class_name'
        self.assertEqual(len(prediction.detected_elements), 1)
        self.assertEqual(prediction.detected_elements[0].class_name, "traffic light")
        self.assertEqual(prediction.detected_elements[0].confidence, 0.72)
        
        # Verify other fields mapped correctly
        self.assertEqual(prediction.recommended_state, "INTERSECTION")
        self.assertEqual(prediction.confidence, 0.95)

    def test_schema_optional_confidence(self):
        raw_json = '{"recommended_state": "NONE"}'
        prediction = ADASPrediction.model_validate_json(raw_json)
        self.assertEqual(prediction.recommended_state, "NONE")
        self.assertIsNone(prediction.confidence)


if __name__ == '__main__':
    unittest.main()
