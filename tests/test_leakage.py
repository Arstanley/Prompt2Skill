from prompt2skill.leakage import check_leakage


def test_verbatim_task_quote_flagged():
    instr = ("read through the population data in population.pdf and income data "
             "in income.xlsx and create a new report called demographic_analysis.xlsx "
             "with four pivot tables grouped by state and income quartile ranges")
    skill = "General tips.\nFor this task: " + instr + "\nAlways verify output."
    rep = check_leakage(skill, {"t1": instr})
    assert rep.flagged and rep.worst()[0] == "t1"


def test_generic_procedures_not_flagged():
    skill = ("---\nname: xlsx\n---\nUse openpyxl to load workbooks. Always save "
             "the output file. Verify cell values after writing. Use pivot logic "
             "by grouping rows and aggregating with sum or count.")
    instr = "create a pivot table summing POPULATION_2023 by STATE in report.xlsx"
    rep = check_leakage(skill, {"t1": instr})
    assert not rep.flagged
