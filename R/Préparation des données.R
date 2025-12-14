install.packages(c(
  "quantmod", "xts", "zoo", "TTR",
  "forecast", "tseries",
  "vars",
  "ggplot2", "ggfortify"
))
library(quantmod)
library(vars)
library(forecast)
library(ggplot2)
install.packages("ggplot2", dependencies = TRUE)
library(ggplot2)

#définir le début et la fin de série 
start_date <- as.Date("2018-01-01")
end_date <- Sys.Date()

#Chargemenet de série
bts <- getSymbols("BTC-USD", src = "yahoo",from=start_date, to=end_date, auto.assign = FALSE)
head(bts)
class(bts)
head(bts)
tail(bts)

#changement en dataframe 
df_bts <- data.frame(Date = index(bts), coredata(bts))
head(df_bts)
start(bts)
end(bts)

#Sauvrager en CSV
write.csv(df_bts, "bitcoins.csv", row.names = FALSE)

test<-read.csv("bitcoins.csv")
test

#Les valeurs manquantes

cat("Valeurs manquantes - Bitcoins :\n")
print(colSums(is.na(df_bts)))


#Les valeurs abérantes

Q1 <- quantile(df_bts$BTC.USD.Close, 0.25)
Q3 <- quantile(df_bts$BTC.USD.Close, 0.75)
IQR_value <- Q3 - Q1

# Définir les bornes
lower_bound <- Q1 - 1.5 * IQR_value
upper_bound <- Q3 + 1.5 * IQR_value

# Identifier les valeurs aberrantes
outliers <- df_bts$BTC.USD.Close[df_bts$BTC.USD.Close < lower_bound | df_bts$BTC.USD.Close > upper_bound]
outliers

#Split train test
n <- nrow(df_bts)
n
train_index <- floor(0.9 * n)
train_index

train_data <- df_bts[1:train_index, ]
test_data <- df_bts[(train_index + 1):n, ]
nrow(train_data)  
nrow(test_data)

#Sauvgarder dans les CSVs

write.csv(train_data, "bts_train.csv", row.names = FALSE)
write.csv(test_data, "bts_test.csv", row.names = FALSE)

