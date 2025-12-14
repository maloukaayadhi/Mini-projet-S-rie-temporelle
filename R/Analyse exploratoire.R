
#Chargement de données

train_df <- train_data
test_df  <- test_data

train_df <- data.frame(Date = as.Date(train_df$Date),
                       coredata(train_df))

# 2. VISUALISATION DE L’ÉVOLUTION TEMPORELLE
p1 <- ggplot(train_df, aes(x = Date, y = BTC.USD.Close)) +
  geom_line(color = "steelblue") +
  labs(title = "Évolution du Bitcoin (BTC-USD) - Train Set",
       x = "Date", y = "Prix de clôture (USD)") +
  theme_minimal()
print(p1)


#MOYENNE MOBILE (MA30)

train_df$MA30 <- zoo::rollmean(train_df$BTC.USD.Close, k = 30, fill = NA)

p2 <- ggplot(train_df, aes(x = Date)) +
  geom_line(aes(y = BTC.USD.Close), color = "steelblue", alpha = 0.6) +
  geom_line(aes(y = MA30), color = "red", size = 1) +
  labs(title = "Tendance Bitcoin - Moyenne Mobile 30 jours",
       x = "Date", y = "Prix (USD)") +
  theme_minimal()

print(p2)


#TEST DE STATIONNARITÉ (ADF)

library(urca)
adf_result <- ur.df(train_df$BTC.USD.Close, type = "drift", selectlags = "AIC")
summary(adf_result)

#ACF / PACF (avec différenciation)
par(mfrow = c(1, 2))
acf(diff(train_df$BTC.USD.Close), main = "ACF - Bitcoin (diff)")
pacf(diff(train_df$BTC.USD.Close), main = "PACF - Bitcoin (diff)")
par(mfrow = c(1, 1))

#OXPLOTS POUR DÉTECTER LES VALEURS ABERRANTES

numeric_cols <- colnames(train_df)[sapply(train_df, is.numeric)]

par(mfrow = c(2, 3))
for (col in numeric_cols) {
  boxplot(train_df[[col]], main = paste("Boxplot -", col),
          col = "skyblue")
}
par(mfrow = c(1, 1))




