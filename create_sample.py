import xlwt
import random
from datetime import datetime, timedelta

random.seed(42)

book = xlwt.Workbook()
sheet = book.add_sheet("Sales")

headers = ["Date", "Sales", "Product", "Region", "Quantity"]

for col, header in enumerate(headers):
    sheet.write(0, col, header)

start = datetime(2025, 1, 1)

for i in range(180):
    date = start + timedelta(days=i)
    sales = round(1000 + i * 8 + random.randint(-150, 250), 2)
    quantity = random.randint(5, 30)

    sheet.write(i + 1, 0, date, xlwt.easyxf(num_format_str="YYYY-MM-DD"))
    sheet.write(i + 1, 1, sales)
    sheet.write(i + 1, 2, random.choice(["Laptop", "Phone", "Tablet", "Accessories"]))
    sheet.write(i + 1, 3, random.choice(["North", "South", "East", "West"]))
    sheet.write(i + 1, 4, quantity)

book.save("data/sales_data.xls")
print("Sample sales dataset created successfully!")
