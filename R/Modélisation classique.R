
# -------------------------------
# 0. Packages nécessaires
# -------------------------------
library(zoo)       # Moyennes mobiles
library(forecast)  # ARIMA, SARIMA
library(vars)      # VAR
library(xts)       # Séries temporelles multivariées
library(tseries)   # GARCH
library(jsonlite)


# -------------------------------
# 1. Import des données
# -------------------------------
train_df <- read.csv("F:/Cours_terminal/Série temporelle/Mini projet/data/bts_train.csv",
                     stringsAsFactors = FALSE)
test_df  <- read.csv("F:/Cours_terminal/Série temporelle/Mini projet/data/bts_test.csv",
                     stringsAsFactors = FALSE)

# Conversion des colonnes numériques
train_df$BTC.USD.Close <- as.numeric(train_df$BTC.USD.Close)
train_df$BTC.USD.Volume <- as.numeric(train_df$BTC.USD.Volume)
test_df$BTC.USD.Close  <- as.numeric(test_df$BTC.USD.Close)
test_df$BTC.USD.Volume <- as.numeric(test_df$BTC.USD.Volume)

# -------------------------------
# 2. Série temporelle
# -------------------------------
ts_train <- ts(train_df$BTC.USD.Close, frequency = 365)

# -------------------------------
# 3. Modèle ARIMA
# -------------------------------
btc_arima <- auto.arima(ts_train, seasonal = FALSE)
summary(btc_arima)

# Prévisions
h_test <- nrow(test_df)
forecast_btc_arima <- forecast(btc_arima, h = h_test)

actual <- test_df$BTC.USD.Close
predicted <- as.numeric(forecast_btc_arima$mean)

# Metrics
mae_fun <- function(actual, predicted) mean(abs(actual - predicted), na.rm = TRUE)
rmse_fun <- function(actual, predicted) sqrt(mean((actual - predicted)^2, na.rm = TRUE))
mape_fun <- function(actual, predicted) mean(abs((actual - predicted)/actual), na.rm = TRUE) * 100

mae_arima  <- mae_fun(actual, predicted)
rmse_arima <- rmse_fun(actual, predicted)
mape_arima <- mape_fun(actual, predicted)

# Graphique
plot(forecast_btc_arima, main = "Prévision ARIMA du prix Bitcoin")
lines(actual, col = "red")
legend("topleft", legend=c("Prévisions","Actual"), col=c("blue","red"), lwd=2)

# Diagnostic des résidus
checkresiduals(btc_arima)

# -------------------------------
# 4. Modèle SARIMA
# -------------------------------
btc_sarima <- auto.arima(ts_train, seasonal = TRUE)
summary(btc_sarima)

# Prévisions
forecast_btc_sarima <- forecast(btc_sarima, h = nrow(test_df))
predicted_sarima <- as.numeric(forecast_btc_sarima$mean)

# Metrics SARIMA
mae_sarima  <- mae_fun(actual, predicted_sarima)
rmse_sarima <- rmse_fun(actual, predicted_sarima)
mape_sarima <- mape_fun(actual, predicted_sarima)

# Graphique
plot(forecast_btc_sarima, main = "Prévision SARIMA du prix Bitcoin")
lines(actual, col = "red")
legend("topleft", legend=c("Prévisions","Actual"), col=c("blue","red"), lwd=2)

# Diagnostics des résidus SARIMA
checkresiduals(btc_sarima)

# -------------------------------
# 5. Préparer les séries pour VAR
# -------------------------------
btc_close <- xts(train_df$BTC.USD.Close, order.by = as.Date(train_df$Date))
btc_volume <- xts(train_df$BTC.USD.Volume, order.by = as.Date(train_df$Date))

merged_train <- merge.xts(btc_close, btc_volume, join = "inner")
colnames(merged_train) <- c("BTC_Close", "BTC_Volume")

# Différencier pour stationnarité
var_train <- na.omit(diff(merged_train))

# Sélection du meilleur lag VAR
lag_sel <- VARselect(var_train, lag.max = 15)$selection["AIC(n)"]
lag_sel <- as.numeric(lag_sel)
if(is.na(lag_sel)) lag_sel <- 1

# Ajustement VAR
var_model <- VAR(var_train, p = lag_sel, type = "const")
summary(var_model)

# Prévisions VAR
var_forecast <- predict(var_model, n.ahead = nrow(test_df))
forecast_btc_var <- var_forecast$fcst$BTC_Close[, "fcst"]

# Metrics VAR
len <- min(length(actual), length(forecast_btc_var))
actual_trim <- actual[1:len]
predicted_trim <- forecast_btc_var[1:len]

mae_var  <- mae_fun(actual_trim, predicted_trim)
rmse_var <- rmse_fun(actual_trim, predicted_trim)
mape_var <- mape_fun(actual_trim, predicted_trim)

# Diagnostics VAR
var_serial_test <- serial.test(var_model, lags.pt = 15, type = "PT.asymptotic")
var_serial_ok   <- var_serial_test$serial$p.value > 0.05

var_arch_test   <- arch.test(var_model)
var_arch_ok     <- var_arch_test$arch$p.value > 0.05

# -------------------------------
# 6. Modèles de volatilité (ARCH/GARCH)
# -------------------------------
btc_ts <- ts(train_df$BTC.USD.Close)

# Ajustement GARCH(1,1)
garch_model <- garch(btc_ts, order = c(1,1))
summary(garch_model)

# Variance conditionnelle estimée
cond_var <- garch_model$fitted.values
cond_var[cond_var < 0] <- NA  # éviter NaN
cond_vol <- sqrt(cond_var)

# Graphique volatilité
plot(cond_vol, type = "l", col = "blue",
     main = "Volatilité conditionnelle BTC (GARCH(1,1))",
     ylab = "Volatilité", xlab = "Temps")
lines(btc_ts, col = "red")
legend("topleft", legend=c("Volatilité","Prix BTC"), col=c("blue","red"), lwd=2)

# Résidus standardisés
residus_std <- residuals(garch_model)/cond_vol
residus_std_clean <- residus_std[!is.na(residus_std)]
acf(residus_std_clean, main="ACF des résidus standardisés")

# -------------------------------
# 7. Résumé des diagnostics
# -------------------------------
results <- list(
  ARIMA = list(mae = mae_arima, rmse = rmse_arima, mape = mape_arima),
  SARIMA = list(mae = mae_sarima, rmse = rmse_sarima, mape = mape_sarima),
  VAR = list(
    lag = lag_sel,
    mae = mae_var, rmse = rmse_var, mape = mape_var,
    serial_ok = var_serial_ok,
    arch_ok   = var_arch_ok
  ),
  GARCH = list(
    resid_ok = Box.test(residus_std_clean, type="Ljung-Box")$p.value > 0.05
  )
)
results


# Export JSON
write(toJSON(results, pretty=TRUE, auto_unbox=TRUE),
      file="F:/Cours_terminal/Série temporelle/Mini projet/model_diagnostics.json")

cat("✅ JSON des diagnostics sauvegardé.\n")

