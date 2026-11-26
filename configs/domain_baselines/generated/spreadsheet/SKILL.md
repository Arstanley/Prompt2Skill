---
name: spreadsheet_inspection_and_editing
description: A skill for inspecting, reading, transforming, and editing local spreadsheet files using Python with openpyxl and pandas, while preserving unrelated workbook contents and verifying the result.
---

# Spreadsheet Inspection and Editing Skill

This skill enables the assistant to work with local Excel workbooks and tabular files, performing tasks such as inspecting workbook structure, reading and transforming data, working with formulas and formatting, and verifying the result. The assistant uses Python with the `openpyxl` and `pandas` libraries, and can also use a shell for file operations.

## 1. Inspecting Workbook Structure

### 1.1. Load the Workbook
- Use `openpyxl.load_workbook()` to load the Excel file.
- Check if the file exists and is accessible.
- Determine if the workbook is in `.xlsx` or `.xls` format.

### 1.2. List Worksheets
- Use `workbook.sheetnames` to get a list of all worksheet names.
- Optionally, print or return the list for user review.

### 1.3. Inspect Worksheet Properties
- For each worksheet, retrieve:
  - Name
  - Dimensions (number of rows and columns)
  - Active cell
  - Freeze panes
  - Merged cells
  - Protection status

### 1.4. Identify Data Ranges
- Identify contiguous data ranges using `worksheet.dimensions`.
- Check for headers and data types in the first few rows.

## 2. Reading and Transforming Data

### 2.1. Read Data into a DataFrame
- Use `pandas.read_excel()` to read a worksheet into a DataFrame.
- Specify the worksheet name or index.
- Handle header rows and skip unnecessary rows.

### 2.2. Transform Data
- Apply standard data transformations such as:
  - Type conversion (e.g., string to numeric)
  - Missing value handling
  - Filtering rows or columns
  - Merging or pivoting data
- Use `pandas` functions like `fillna()`, `dropna()`, `astype()`, `merge()`, and `pivot()`.

### 2.3. Write Transformed Data Back
- Write the transformed DataFrame back to the worksheet using `DataFrame.to_excel()`.
- Ensure that the data is written to the correct worksheet and starting cell.
- Preserve any existing formatting and formulas in the worksheet.

## 3. Working with Formulas and Formatting

### 3.1. Preserve and Update Formulas
- When reading or writing data, ensure that formulas are not overwritten.
- Use `openpyxl` to access and update cell formulas directly.
- Be cautious when overwriting cells that contain formulas.

### 3.2. Apply Formatting
- Use `openpyxl.styles` to apply formatting such as:
  - Font (size, color, bold, italic)
  - Fill (background color)
  - Borders
  - Alignment
- Apply formatting to specific cells or ranges.

### 3.3. Preserve Unrelated Contents
- When modifying a worksheet, ensure that unrelated cells (e.g., charts, images, or other worksheets) are not altered.
- Use `openpyxl` to selectively modify only the intended cells or ranges.

## 4. Saving and Verifying the Result

### 4.1. Save the Modified Workbook
- Use `workbook.save()` to save the modified workbook to a new or existing file.
- If saving to a new file, ensure the file path is correct and the file is not already open.

### 4.2. Verify the Output
- Reopen the saved workbook to verify that the changes were applied correctly.
- Check for:
  - Data accuracy
  - Formula correctness
  - Formatting consistency
  - Worksheet structure
- Optionally, compare the original and modified files using a diff tool or manual inspection.

### 4.3. Clean Up
- Close the workbook and release any resources.
- Delete temporary files if used.
- Confirm the final output file is ready for the user.

## 5. Common Pitfalls and Checks

### 5.1. Data Type Mismatches
- Ensure that numeric values are not stored as strings and vice versa.
- Check for inconsistent date formats.

### 5.2. Formula Errors
- Avoid overwriting cells with formulas.
- Test formulas after modification to ensure they still work as intended.

### 5.3. Formatting Loss
- When using `pandas` to read and write Excel files, formatting is not preserved.
- Use `openpyxl` for formatting tasks to maintain consistency.

### 5.4. Worksheet Overwriting
- Be cautious when writing to a worksheet to avoid overwriting unrelated data.
- Use `openpyxl` to selectively update only the intended cells.

### 5.5. File Locking
- Ensure the file is not open in another application before attempting to save.
- Handle file access errors gracefully.

By following these procedures, the assistant can effectively inspect, read, transform, and edit local spreadsheet files while preserving unrelated workbook contents and verifying the result.
