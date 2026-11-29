from educode.ast_parser import ASTParser
from educode.ingestion import IngestionService
from pathlib import Path

service = IngestionService()
service.process_file(str(Path("test_data.jsonl")))
print("Accepted:", [s.student_id for s in service.accepted])

parser = ASTParser()
for i, s1 in enumerate(service.accepted):
    for s2 in service.accepted[i+1:]:
        sim = parser.structural_similarity(s1.code, s2.code)
        print(f"{s1.student_id} vs {s2.student_id}: AST={sim}")
