import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import os

# NSE ticker uses .NS
ticker_symbol = "NDL.NS"

print("Downloading data...")

stock = yf.Ticker(ticker_symbol)
data = stock.history(period="6mo")

# Save CSV
file_name = "NDL_6_month_data.csv"
data.to_csv(file_name)

print("✅ File saved successfully!")
print("Saved at:", os.getcwd())

# Reset index so Date becomes a column
data.reset_index(inplace=True)

# Check missing values
print("\nMissing values:\n", data.isnull().sum())

# Drop missing values if any
data.dropna(inplace=True)

print("Final Data Shape:", data.shape)

# Feature Engineering

# Daily Return
data["Daily_Return"] = data["Close"].pct_change()

# 20-Day Moving Average
data["MA20"] = data["Close"].rolling(window=20).mean()

# 50-Day Moving Average
data["MA50"] = data["Close"].rolling(window=50).mean()

# Volatility (rolling 20-day std)
data["Volatility"] = data["Daily_Return"].rolling(window=20).std()

# Improved Price plot 
plt.figure()
plt.plot(data["Date"], data["Close"])
plt.plot(data["Date"], data["MA20"])
plt.plot(data["Date"], data["MA50"])

plt.title("NDL Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("images/price_plot.png")
plt.show()

# Volatility plot

plt.figure()
plt.plot(data["Date"], data["Volatility"])
plt.title("20-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("images/volatility_plot.png")
plt.show()

# Performance Metrics
start_price = data["Close"].iloc[0]
end_price = data["Close"].iloc[-1]

total_return = ((end_price - start_price) / start_price) * 100
average_daily_return = data["Daily_Return"].mean() * 100
volatility = data["Daily_Return"].std() * 100

print("Total 6-Month Return: {:.2f}%".format(total_return))
print("Average Daily Return: {:.4f}%".format(average_daily_return))
print("Daily Volatility: {:.4f}%".format(volatility))

# Adding RSI
def calculate_rsi(prices, window=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

data["RSI"] = calculate_rsi(data["Close"])

# Plot RSI
plt.figure()
plt.plot(data["Date"], data["RSI"])
plt.title("Relative Strength Index (RSI)")
plt.xlabel("Date")  
plt.ylabel("RSI")
plt.axhline(70, color='red', linestyle='--')
plt.axhline(30, color='green', linestyle='--')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("images/rsi_plot.png")
plt.show()
