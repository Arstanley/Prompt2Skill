**SCORING NOTE**: The output workbook is checked by reading the stored value of each cell in answer_position; formulas are NOT recalculated during checking. openpyxl saves formulas without their computed results, so a formula cell written with openpyxl is read as empty. If you write formulas, recalculate the saved file before finishing so their results are stored (the formulas are kept), for example:

cd {working_dir} && soffice -env:UserInstallation=file://{working_dir}/.lo_profile --headless --calc --convert-to xlsx --outdir {working_dir}/recalc {output_path} && mv {working_dir}/recalc/{output_name} {output_path}

If formulas are not requested, writing the computed values directly is also fine.
