from io import BytesIO
import unittest
from zipfile import ZipFile

from scripts.audit_dfood_tj import NS, summarize


class DFoodTJAuditTests(unittest.TestCase):
    def test_summary_counts_only_named_positive_weights_with_a_matching_image(self):
        rows = [
            {"A": "Image ID", "D": "Food Name", "F": "Weight (g)"},
            {"A": "0001.png", "B": "not-for-export", "D": "米饭", "F": "70"},
            {"A": "3", "D": "未配对", "F": "40"},
            {"A": "2", "D": "无效", "F": "NaN"},
            {"A": "2", "F": "60"},
            {},
        ]
        xml_rows = []
        for index, row in enumerate(rows, 1):
            cells = ''.join(f'<c r="{column}{index}" t="inlineStr"><is><t>{value}</t></is></c>'
                            for column, value in row.items())
            xml_rows.append(f'<row r="{index}">{cells}</row>')
        buffer = BytesIO()
        with ZipFile(buffer, "w") as workbook:
            workbook.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{NS["x"]}"><sheetData>'
                              f'{"".join(xml_rows)}</sheetData></worksheet>')

        summary = summarize(buffer.getvalue(), {"1", "2"})
        self.assertEqual(summary["positive_finite_grams_rows"], 3)
        self.assertEqual(summary["positive_named_rows_joined_to_archive_image"], 1)
        self.assertEqual(summary["positive_weight_rows_without_archive_image"], 1)
        self.assertEqual(summary["positive_weight_rows_without_dish_name"], 1)
        self.assertEqual(summary["invalid_or_missing_weight_rows"], 1)
        self.assertEqual(summary["blank_rows"], 1)
        self.assertEqual(summary["top_named_row_counts"], [("米饭", 1)])
        self.assertNotIn("not-for-export", str(summary))
