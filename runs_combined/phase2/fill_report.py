t = open("report_template.md", encoding="utf-8").read()
m = open("master_table.md", encoding="utf-8").read()
open("PHASE2_REPORT.md", "w", encoding="utf-8").write(t.replace("{{MASTER}}", m))
