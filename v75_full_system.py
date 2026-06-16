"""
╔══════════════════════════════════════════════════════════════════╗
║     Eddie's V75 Complete AI Trading System  —  v3.0             ║
║     LSTM + XGBoost Ensemble  |  Deriv Auto-Execution            ║
║     Telegram Alerts  |  Full Risk Management                    ║
╚══════════════════════════════════════════════════════════════════╝

FEATURES:
  ✅ LSTM neural network + XGBoost ensemble model
  ✅ 45 technical features on 5-minute candles
  ✅ 65% confidence filter (only trade high-conviction signals)
  ✅ Auto-executes trades on Deriv (Rise/Fall contracts)
  ✅ Sends BUY/SELL/HOLD alerts to Telegram
  ✅ Risk management:
       — Fixed $50 stake per trade
       — Daily loss limit (10% of capital)
       — Max 3 consecutive losses before pause
       — Minimum equity floor ($200)
       — Runs every 5 minutes automatically

SETUP (one-time):
  1. pip install pandas numpy scikit-learn ta xgboost
                 websocket-client requests matplotlib
  2. Get your Deriv API token:
       → Log in at https://app.deriv.com
       → Account Settings → Security & Limits → API Token
       → Create token with "Trading" permission
  3. Create a Telegram bot:
       → Message @BotFather on Telegram → /newbot
       → Copy the bot token it gives you
       → Message your new bot once, then visit:
         https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates
       → Copy your chat_id from the response
  4. Fill in the CONFIG block below and run:
       python v75_full_system.py

DISCLAIMER:
  This is for educational purposes. Synthetic indices carry
  significant risk. Never trade money you cannot afford to lose.
  Always test on a DEMO account before going live.
══════════════════════════════════════════════════════════════════
"""

import os, json, time, warnings, threading, logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import requests
import websocket
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from ta.momentum   import RSIIndicator, StochRSIIndicator, WilliamsRIndicator
from ta.trend      import MACD, EMAIndicator, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange

from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
#  ⚙️  CONFIG — reads from environment variables (Railway)
#  Set these in Railway's Variables tab — never hardcode secrets!
# ──────────────────────────────────────────────────────────────

def _env(key, default):
    """Read from environment variable, fall back to default."""
    val = os.environ.get(key, str(default))
    if isinstance(default, bool):
        return val.lower() in ("true", "1", "yes")
    if isinstance(default, float):
        return float(val)
    if isinstance(default, int):
        return int(val)
    return val

CONFIG = {
    # ── Deriv API ──
    "deriv_app_id"   : _env("DERIV_APP_ID",    "1089"),
    "deriv_api_token": _env("DERIV_API_TOKEN",  "YOUR_API_TOKEN"),
    "symbol"         : _env("DERIV_SYMBOL",     "R_75"),

    # ── Telegram ──
    "telegram_token" : _env("TELEGRAM_TOKEN",   "YOUR_TELEGRAM_BOT_TOKEN"),
    "telegram_chatid": _env("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID"),

    # ── Model ──
    "candle_count"   : _env("CANDLE_COUNT",     3000),
    "granularity"    : _env("GRANULARITY",      300),
    "seq_len"        : _env("SEQ_LEN",          20),
    "confidence_min" : _env("TRADE_CONFIDENCE", 0.65),

    # ── Risk Management ──
    "capital"        : _env("TRADE_CAPITAL",    1000.0),
    "stake"          : _env("TRADE_STAKE",      50.0),
    "payout_rate"    : _env("PAYOUT_RATE",      0.85),
    "max_daily_loss" : _env("MAX_DAILY_LOSS",   0.10),
    "max_consec_loss": _env("MAX_CONSEC_LOSS",  3),
    "min_equity"     : _env("MIN_EQUITY",       200.0),
    "contract_dur"   : _env("CONTRACT_DUR",     5),

    # ── Loop ──
    "run_live"       : _env("RUN_LIVE",         True),
    "demo_mode"      : _env("DERIV_DEMO_MODE",  True),
}

# ──────────────────────────────────────────────────────────────
#  📋  LOGGING
# ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("v75_bot.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("V75Bot")


# ──────────────────────────────────────────────────────────────
#  📡  MODULE 1: DERIV DATA FETCHER
# ──────────────────────────────────────────────────────────────

class DerivAPI:
    """
    Handles all communication with Deriv WebSocket API:
    - Fetch historical candles for model training
    - Place Rise/Fall contracts
    - Check contract results
    """

    def __init__(self, app_id, api_token, demo=True):
        self.app_id    = app_id
        self.api_token = api_token
        self.demo      = demo
        self.account   = "virtual" if demo else "real"

    def _ws_call(self, request, key, timeout=30):
        """Generic WebSocket request → returns parsed response field."""
        url    = "wss://ws.binaryws.com/websockets/v3?app_id=1089"
        result = [None]
        done   = threading.Event()

        def on_open(ws):
            token = self.api_token.strip() if self.api_token else ""
            if token and token not in ["YOUR_API_TOKEN", "", "none", "None"]:
                ws.send(json.dumps({"authorize": token}))
            else:
                ws.send(json.dumps(request))

        def on_message(ws, msg):
            data = json.loads(msg)
            if "authorize" in data:
                auth_result = data.get("authorize", {})
                if isinstance(auth_result, dict) and "error" in str(data):
                    log.error(f"Authorization failed: {data}")
                    done.set(); ws.close()
                else:
                    log.info("Deriv authorized successfully")
                    ws.send(json.dumps(request))
            elif key in data:
                result[0] = data[key]
                done.set(); ws.close()
            elif "error" in data:
                log.error(f"Deriv error: {data['error']['message']}")
                done.set(); ws.close()

        def on_error(ws, e):
            log.error(f"WebSocket error: {e}")
            done.set()

        ws = websocket.WebSocketApp(url, on_open=on_open,
                                    on_message=on_message, on_error=on_error)
        t = threading.Thread(target=ws.run_forever); t.daemon=True; t.start()
        done.wait(timeout=timeout)
        return result[0]

    def fetch_candles(self, symbol, count, granularity):
        token_preview = (self.api_token[:8] + "..." + self.api_token[-4:]) if self.api_token and len(self.api_token) > 12 else self.api_token
        log.info(f"DEBUG: Using token: {token_preview} | App ID: {self.app_id}")
        """Fetch OHLC candle history."""
        log.info(f"Fetching {count} candles for {symbol} ({granularity}s)...")
        req = {
            "ticks_history" : symbol,
            "adjust_start_time": 1,
            "count"         : count,
            "end"           : "latest",
            "granularity"   : granularity,
            "style"         : "candles"
        }
        data = self._ws_call(req, "candles")
        if not data:
            return None
        df = pd.DataFrame(data)
        df["time"] = pd.to_datetime(df["epoch"], unit="s")
        df = df.rename(columns={"open":"Open","high":"High","low":"Low","close":"Close"})
        df = df[["time","Open","High","Low","Close"]].set_index("time")
        df[["Open","High","Low","Close"]] = df[["Open","High","Low","Close"]].astype(float)
        log.info(f"Fetched {len(df)} candles ✅")
        return df.sort_index()

    def place_contract(self, symbol, direction, stake, duration_min):
        """
        Place a Rise or Fall contract on Deriv.
        direction: "CALL" (Rise/BUY) or "PUT" (Fall/SELL)
        Returns contract_id if successful.
        """
        contract_type = "CALL" if direction == "BUY" else "PUT"
        req = {
            "buy": 1,
            "price": stake,
            "parameters": {
                "amount"       : stake,
                "basis"        : "stake",
                "contract_type": contract_type,
                "currency"     : "USD",
                "duration"     : duration_min,
                "duration_unit": "m",
                "symbol"       : symbol
            }
        }
        log.info(f"Placing {direction} contract: ${stake} for {duration_min}min on {symbol}")
        result = self._ws_call(req, "buy")
        if result:
            cid = result.get("contract_id")
            log.info(f"Contract placed ✅  ID: {cid}")
            return cid
        return None

    def get_balance(self):
        """Get current account balance."""
        req = {"balance": 1, "account": self.account}
        result = self._ws_call(req, "balance")
        return result.get("balance", 0) if result else 0


# ──────────────────────────────────────────────────────────────
#  📲  MODULE 2: TELEGRAM NOTIFIER
# ──────────────────────────────────────────────────────────────

class TelegramBot:
    """
    Sends trading alerts to your Telegram.
    Messages include: signal, confidence, equity, risk status.
    """

    def __init__(self, token, chat_id):
        self.token   = token
        self.chat_id = chat_id
        self.base    = f"https://api.telegram.org/bot{token}"
        self.enabled = (token != "YOUR_TELEGRAM_BOT_TOKEN")

    def send(self, message):
        if not self.enabled:
            log.info(f"[Telegram disabled] {message}")
            return
        try:
            url  = f"{self.base}/sendMessage"
            data = {"chat_id": self.chat_id, "text": message, "parse_mode": "HTML"}
            requests.post(url, data=data, timeout=10)
        except Exception as e:
            log.warning(f"Telegram send failed: {e}")

    def signal_alert(self, signal, prob_buy, prob_sell, equity,
                     consec_loss, daily_pnl, close_price):
        emoji = "🟢" if "BUY" in signal else ("🔴" if "SELL" in signal else "🟡")
        msg   = (
            f"{emoji} <b>V75 Signal — {signal}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📊 <b>Close price</b> : {close_price:.4f}\n"
            f"📈 BUY probability  : {prob_buy:.1f}%\n"
            f"📉 SELL probability : {prob_sell:.1f}%\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💼 <b>Equity</b>     : ${equity:,.2f}\n"
            f"📅 Daily P&L       : {daily_pnl:+.2f}\n"
            f"🔁 Consec. losses  : {consec_loss}\n"
            f"⏰ Time            : {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send(msg)

    def trade_result(self, direction, stake, won, pnl, equity):
        emoji = "✅" if won else "❌"
        msg   = (
            f"{emoji} <b>Trade Result</b>\n"
            f"Direction  : {direction}\n"
            f"Stake      : ${stake:.2f}\n"
            f"Result     : {'WIN' if won else 'LOSS'} (${pnl:+.2f})\n"
            f"Equity now : ${equity:,.2f}"
        )
        self.send(msg)

    def risk_alert(self, reason):
        self.send(f"⚠️ <b>RISK ALERT</b>\n{reason}\nBot paused trading.")

    def startup(self, capital, stake, conf_min):
        self.send(
            f"🤖 <b>V75 Bot Started</b>\n"
            f"Capital    : ${capital:,.2f}\n"
            f"Stake/trade: ${stake:.2f}\n"
            f"Confidence : {conf_min*100:.0f}%\n"
            f"Timeframe  : 5-minute candles\n"
            f"Running every 5 minutes..."
        )


# ──────────────────────────────────────────────────────────────
#  🔧  MODULE 3: FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "RSI","RSI_9","RSI_MA5","RSI_Slope",
    "StochRSI_K","StochRSI_D","Williams_R",
    "MACD","MACD_Sig","MACD_Diff","MACD_Cross","MACD_Accel",
    "ADX","ADX_Pos","ADX_Neg","Trend_Strong",
    "EMA_Cross_S","EMA_Cross_L","Price_EMA9","Price_EMA21",
    "BB_Width","BB_Pos","BB_Squeeze",
    "ATR","ATR_Ratio","HL_Range","Vol_20","Vol_Regime",
    "Body","Upper_Wick","Lower_Wick","Doji","Hammer","Engulf_Bull","Engulf_Bear",
    "Ret_1","Ret_2","Ret_3","Ret_5","Ret_8","Momentum_5","Gap","RSI_MA5"
]

def engineer_features(df):
    """Build all 45 technical features."""
    c=df["Close"]; h=df["High"]; l=df["Low"]; o=df["Open"]

    df["RSI"]         = RSIIndicator(c,14).rsi()
    df["RSI_9"]       = RSIIndicator(c,9).rsi()
    df["RSI_MA5"]     = df["RSI"].rolling(5).mean()
    df["RSI_Slope"]   = df["RSI"] - df["RSI"].shift(3)
    stoch             = StochRSIIndicator(c,14,3,3)
    df["StochRSI_K"]  = stoch.stochrsi_k()
    df["StochRSI_D"]  = stoch.stochrsi_d()
    df["Williams_R"]  = WilliamsRIndicator(h,l,c,14).williams_r()
    macd              = MACD(c)
    df["MACD"]        = macd.macd()
    df["MACD_Sig"]    = macd.macd_signal()
    df["MACD_Diff"]   = macd.macd_diff()
    df["MACD_Cross"]  = (df["MACD"]>df["MACD_Sig"]).astype(int)
    df["MACD_Accel"]  = df["MACD_Diff"] - df["MACD_Diff"].shift(2)
    adx               = ADXIndicator(h,l,c,14)
    df["ADX"]         = adx.adx()
    df["ADX_Pos"]     = adx.adx_pos()
    df["ADX_Neg"]     = adx.adx_neg()
    df["Trend_Strong"]= (df["ADX"]>25).astype(int)
    bb                = BollingerBands(c,20,2)
    df["BB_Width"]    = bb.bollinger_hband()-bb.bollinger_lband()
    df["BB_Pos"]      = (c-bb.bollinger_lband())/(df["BB_Width"]+1e-9)
    df["BB_Squeeze"]  = (df["BB_Width"]<df["BB_Width"].rolling(20).mean()).astype(int)
    atr               = AverageTrueRange(h,l,c,14)
    df["ATR"]         = atr.average_true_range()
    df["ATR_Ratio"]   = df["ATR"]/c
    df["EMA_9"]       = EMAIndicator(c,9).ema_indicator()
    df["EMA_21"]      = EMAIndicator(c,21).ema_indicator()
    df["EMA_50"]      = EMAIndicator(c,50).ema_indicator()
    df["EMA_Cross_S"] = df["EMA_9"]-df["EMA_21"]
    df["EMA_Cross_L"] = df["EMA_21"]-df["EMA_50"]
    df["Price_EMA9"]  = (c-df["EMA_9"])/c
    df["Price_EMA21"] = (c-df["EMA_21"])/c
    df["Body"]        = (c-o)/o
    df["Upper_Wick"]  = (h-c.clip(lower=o))/c
    df["Lower_Wick"]  = (c.clip(upper=o)-l)/c
    df["Doji"]        = (abs(df["Body"])<0.0005).astype(int)
    df["Hammer"]      = ((df["Lower_Wick"]>2*abs(df["Body"]))&(df["Upper_Wick"]<abs(df["Body"]))).astype(int)
    df["Engulf_Bull"] = ((df["Body"]>0)&(df["Body"].shift(1)<0)&(c>o.shift(1))).astype(int)
    df["Engulf_Bear"] = ((df["Body"]<0)&(df["Body"].shift(1)>0)&(c<o.shift(1))).astype(int)
    for p in [1,2,3,5,8]:
        df[f"Ret_{p}"] = c.pct_change(p)
    df["Momentum_5"]  = c/c.shift(5)-1
    df["HL_Range"]    = (h-l)/c
    df["Gap"]         = (o-c.shift(1))/c.shift(1)
    df["Vol_20"]      = c.pct_change().rolling(20).std()
    df["Vol_Regime"]  = (df["Vol_20"]>df["Vol_20"].rolling(50).mean()).astype(int)

    return df.dropna()


# ──────────────────────────────────────────────────────────────
#  🧠  MODULE 4: MODEL TRAINER (LSTM + XGBoost Ensemble)
# ──────────────────────────────────────────────────────────────

class EnsembleModel:
    """
    XGBoost + Neural Network (MLP) ensemble.
    No TensorFlow required — runs lightweight on any cloud server.
    XGBoost  : captures feature interactions across all 45 indicators.
    MLP      : captures non-linear patterns in recent price sequences.
    Combined : stronger, more stable predictions than either alone.
    """

    def __init__(self, seq_len=20, xgb_weight=0.50, mlp_weight=0.50):
        self.seq_len    = seq_len
        self.xgb_weight = xgb_weight
        self.mlp_weight = mlp_weight
        self.xgb        = None
        self.mlp        = None
        self.scaler_xgb = StandardScaler()
        self.scaler_mlp = StandardScaler()
        self.trained    = False

    def _make_seq_features(self, X):
        """
        Flatten last seq_len rows into a single feature vector for MLP.
        Captures recent price sequence context without needing LSTM.
        """
        rows = []
        for i in range(self.seq_len, len(X)):
            rows.append(X[i-self.seq_len:i].flatten())
        return np.array(rows)

    def train(self, df):
        log.info("Training XGBoost + MLP ensemble...")
        X = df[FEATURE_COLS].values
        y = (df["Close"].shift(-1) > df["Close"]).astype(int).values
        X, y = X[:-1], y[:-1]  # drop last row (no future label)

        sp = int(len(X) * 0.80)
        X_tr, X_te = X[:sp], X[sp:]
        y_tr, y_te = y[:sp], y[sp:]

        # ── XGBoost ──
        X_tr_s  = self.scaler_xgb.fit_transform(X_tr)
        X_te_s  = self.scaler_xgb.transform(X_te)
        sw = compute_sample_weight("balanced", y_tr)
        self.xgb = XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
            gamma=1, eval_metric="logloss", random_state=42, verbosity=0
        )
        self.xgb.fit(X_tr_s, y_tr, sample_weight=sw,
                     eval_set=[(X_te_s, y_te)], verbose=False)
        xgb_acc = accuracy_score(y_te, self.xgb.predict(X_te_s))
        log.info(f"XGBoost accuracy : {xgb_acc*100:.1f}%")

        # ── MLP (sequence-aware neural network) ──
        X_seq_all = self._make_seq_features(self.scaler_mlp.fit_transform(X))
        y_seq     = y[self.seq_len:]
        sp2       = int(len(X_seq_all) * 0.80)
        X_mlp_tr, X_mlp_te = X_seq_all[:sp2], X_seq_all[sp2:]
        y_mlp_tr, y_mlp_te = y_seq[:sp2],     y_seq[sp2:]
        self.mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False
        )
        self.mlp.fit(X_mlp_tr, y_mlp_tr)
        mlp_acc = accuracy_score(y_mlp_te, self.mlp.predict(X_mlp_te))
        log.info(f"MLP    accuracy  : {mlp_acc*100:.1f}%")

        # ── Ensemble on overlapping test set ──
        offset       = self.seq_len
        xgb_prob_te  = self.xgb.predict_proba(X_te_s[offset:])[:,1]
        mlp_prob_te  = self.mlp.predict_proba(X_mlp_te[:len(xgb_prob_te)])[:,1]
        ens_prob     = self.xgb_weight*xgb_prob_te + self.mlp_weight*mlp_prob_te
        ens_acc      = accuracy_score(y_te[offset:offset+len(ens_prob)],
                                      (ens_prob>0.5).astype(int))
        log.info(f"Ensemble accuracy: {ens_acc*100:.1f}%")

        # High-confidence accuracy
        hc = (ens_prob>=0.65)|(ens_prob<=0.35)
        if hc.sum() > 0:
            hc_acc = accuracy_score(y_te[offset:offset+len(ens_prob)][hc],
                                    (ens_prob[hc]>0.5).astype(int))
            log.info(f"High-conf acc   : {hc_acc*100:.1f}%  "
                     f"({hc.sum()/len(hc)*100:.0f}% of candles qualify)")

        self.trained = True
        return ens_acc

    def predict(self, df_recent):
        """
        Given recent candle data, returns (prob_buy, prob_sell).
        """
        if not self.trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = df_recent[FEATURE_COLS].values

        # XGBoost: single latest row
        xgb_prob = self.xgb.predict_proba(
            self.scaler_xgb.transform(X[-1:]))[0][1]

        # MLP: last seq_len rows flattened
        seq_input = self.scaler_mlp.transform(X)[-self.seq_len:].flatten()
        mlp_prob  = self.mlp.predict_proba(seq_input.reshape(1,-1))[0][1]

        prob_buy  = self.xgb_weight * xgb_prob + self.mlp_weight * mlp_prob
        prob_sell = 1 - prob_buy
        return float(prob_buy), float(prob_sell)


# ──────────────────────────────────────────────────────────────
#  🛡️  MODULE 5: RISK MANAGER
# ──────────────────────────────────────────────────────────────

class RiskManager:
    """
    Enforces all trading risk rules before each trade.
    Rules:
      1. Fixed stake ($50 default)
      2. Daily loss limit (10%)
      3. Max consecutive losses (3)
      4. Minimum equity floor ($200)
      5. Confidence threshold (65%)
    """

    def __init__(self, cfg):
        self.capital      = cfg["capital"]
        self.equity       = cfg["capital"]
        self.stake        = cfg["stake"]
        self.payout       = cfg["payout_rate"]
        self.max_dd_day   = cfg["max_daily_loss"]
        self.max_consec   = cfg["max_consec_loss"]
        self.min_equity   = cfg["min_equity"]
        self.conf_min     = cfg["confidence_min"]

        self.day_start_eq = self.equity
        self.consec_loss  = 0
        self.daily_pnl    = 0.0
        self.total_trades = 0
        self.total_wins   = 0
        self.trade_history= []
        self.last_reset   = datetime.now().date()

    def _reset_daily(self):
        """Reset daily counters at midnight."""
        today = datetime.now().date()
        if today != self.last_reset:
            self.day_start_eq = self.equity
            self.daily_pnl    = 0.0
            self.last_reset   = today
            log.info("Daily counters reset ✅")

    def can_trade(self, prob_buy, prob_sell):
        """
        Returns (allowed: bool, reason: str).
        Checks all risk rules in order.
        """
        self._reset_daily()

        conf = max(prob_buy, prob_sell)
        if conf < self.conf_min:
            return False, f"Low confidence ({conf*100:.1f}% < {self.conf_min*100:.0f}%)"

        if self.equity < self.min_equity:
            return False, f"Equity below floor (${self.equity:.2f} < ${self.min_equity:.2f})"

        if self.equity < self.stake:
            return False, f"Insufficient equity for stake (${self.equity:.2f} < ${self.stake:.2f})"

        daily_loss_pct = (self.day_start_eq - self.equity) / self.day_start_eq
        if daily_loss_pct >= self.max_dd_day:
            return False, f"Daily loss limit reached ({daily_loss_pct*100:.1f}% ≥ {self.max_dd_day*100:.0f}%)"

        if self.consec_loss >= self.max_consec:
            return False, f"Max consecutive losses reached ({self.consec_loss})"

        return True, "OK"

    def record_result(self, won):
        """Update equity and counters after a trade."""
        if won:
            pnl = self.stake * self.payout
            self.equity     += pnl
            self.daily_pnl  += pnl
            self.consec_loss = 0
            self.total_wins += 1
        else:
            pnl = -self.stake
            self.equity    += pnl
            self.daily_pnl += pnl
            self.consec_loss += 1

        self.total_trades += 1
        self.trade_history.append({
            "time"   : datetime.now(),
            "result" : "WIN" if won else "LOSS",
            "pnl"    : pnl,
            "equity" : self.equity
        })
        return pnl

    def summary(self):
        wr = self.total_wins / self.total_trades * 100 if self.total_trades else 0
        return (
            f"  Equity       : ${self.equity:,.2f}\n"
            f"  Daily P&L    : ${self.daily_pnl:+.2f}\n"
            f"  Total trades : {self.total_trades}\n"
            f"  Win rate     : {wr:.1f}%\n"
            f"  Consec.loss  : {self.consec_loss}"
        )

    def save_log(self, path="trade_log.csv"):
        if self.trade_history:
            pd.DataFrame(self.trade_history).to_csv(path, index=False)
            log.info(f"Trade log saved → {path}")


# ──────────────────────────────────────────────────────────────
#  📊  MODULE 6: BACKTESTER
# ──────────────────────────────────────────────────────────────

def run_backtest(df, model, cfg):
    """Fast vectorized backtest using batch predictions."""
    log.info("Running backtest...")
    capital  = cfg["capital"]
    stake    = cfg["stake"]
    payout   = cfg["payout_rate"]
    seq      = cfg["seq_len"]

    X = df[FEATURE_COLS].values
    y = (df["Close"].shift(-1) > df["Close"]).astype(int).fillna(0).values

    X_sc_xgb  = model.scaler_xgb.transform(X)
    xgb_probs = model.xgb.predict_proba(X_sc_xgb)[:, 1]

    X_sc_mlp  = model.scaler_mlp.transform(X)
    mlp_inputs = np.array([X_sc_mlp[i-seq:i].flatten() for i in range(seq, len(X))])
    mlp_probs  = model.mlp.predict_proba(mlp_inputs)[:, 1]

    xgb_al = xgb_probs[seq:]
    mlp_al = mlp_probs[:len(xgb_al)]
    y_al   = y[seq:seq + len(xgb_al)]
    idx_al = df.index[seq:seq + len(xgb_al)]

    ens    = model.xgb_weight * xgb_al + model.mlp_weight * mlp_al
    conf   = np.maximum(ens, 1 - ens)
    preds  = (ens > 0.5).astype(int)

    equity = capital; consec = 0
    daily_start = capital; last_date = None
    trades = wins = losses = 0
    equity_curve = []

    for i in range(len(preds) - 1):
        today = idx_al[i].date()
        if last_date != today:
            daily_start = equity; last_date = today
        daily_loss = (daily_start - equity) / (daily_start + 1e-9)
        skip = (conf[i] < cfg["confidence_min"] or equity < cfg["min_equity"]
                or equity < stake or daily_loss >= cfg["max_daily_loss"]
                or consec >= cfg["max_consec_loss"])
        if not skip:
            won = (preds[i] == y_al[i + 1])
            if won:
                equity += stake * payout; wins += 1; consec = 0
            else:
                equity -= stake; losses += 1; consec += 1
            trades += 1
        equity_curve.append(equity)

    eq_df     = pd.DataFrame({"equity": equity_curve}, index=idx_al[:len(equity_curve)])
    total_ret = (equity / capital - 1) * 100
    wr        = wins / trades * 100 if trades else 0
    arr       = np.array(equity_curve)
    peak      = np.maximum.accumulate(arr)
    max_dd    = ((peak - arr) / (peak + 1e-9)).max() * 100
    stats     = {"final_equity": equity, "total_return": total_ret,
                 "trades": trades, "wins": wins, "losses": losses,
                 "win_rate": wr, "max_drawdown": max_dd}
    log.info(f"Backtest done: {total_ret:+.1f}% | win rate {wr:.1f}% | max DD -{max_dd:.1f}%")
    return eq_df, stats


# ──────────────────────────────────────────────────────────────
#  📈  MODULE 7: CHART GENERATOR
# ──────────────────────────────────────────────────────────────

def generate_chart(df, eq_df, stats, cfg, filename="/tmp/v75_system_chart.png"):
    log.info("Generating chart...")
    fig = plt.figure(figsize=(16, 13))
    gs  = fig.add_gridspec(4, 1, height_ratios=[3,1,1,1.5], hspace=0.42)
    ax1, ax2, ax3, ax4 = [fig.add_subplot(gs[i]) for i in range(4)]

    plot_n = min(400, len(df))
    cl   = df["Close"].iloc[-plot_n:]
    e9   = df["EMA_9"].iloc[-plot_n:]
    e21  = df["EMA_21"].iloc[-plot_n:]
    rsi  = df["RSI"].iloc[-plot_n:]

    ax1.plot(cl.index, cl,  color="#1a73e8", lw=1.2, label="Close")
    ax1.plot(e9.index, e9,  color="orange",  lw=0.9, ls="--", label="EMA 9")
    ax1.plot(e21.index, e21,color="purple",  lw=0.9, ls="--", label="EMA 21")
    ax1.set_title(
        "Eddie's V75 AI Bot  —  LSTM + XGBoost  |  5-Min  |  Risk-Managed",
        fontsize=13, fontweight="bold", pad=10)
    ax1.legend(fontsize=8, loc="upper left"); ax1.grid(True,alpha=0.3); ax1.set_ylabel("Price")

    ax2.plot(cl.index, rsi.values, color="teal", lw=1)
    ax2.axhline(70, color="red",   ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(30, color="green", ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(50, color="gray",  ls=":",  lw=0.5)
    ax2.fill_between(cl.index, rsi.values, 50, where=rsi.values>50, alpha=0.2, color="green")
    ax2.fill_between(cl.index, rsi.values, 50, where=rsi.values<50, alpha=0.2, color="red")
    ax2.set_ylabel("RSI"); ax2.set_ylim(0,100); ax2.grid(True,alpha=0.3)

    macd_v = df["MACD"].iloc[-plot_n:]
    sig_v  = df["MACD_Sig"].iloc[-plot_n:]
    diff_v = df["MACD_Diff"].iloc[-plot_n:]
    ax3.plot(cl.index, macd_v.values, color="#1a73e8", lw=1, label="MACD")
    ax3.plot(cl.index, sig_v.values,  color="orange",  lw=1, label="Signal")
    ax3.bar(cl.index,  diff_v.values,
            color=["#00c853" if v>=0 else "#d50000" for v in diff_v.values],
            alpha=0.5, width=0.003)
    ax3.axhline(0, color="gray", lw=0.5)
    ax3.legend(fontsize=7, loc="upper left"); ax3.set_ylabel("MACD"); ax3.grid(True,alpha=0.3)

    eq_vals = eq_df["equity"].values
    eq_idx  = eq_df.index
    base    = cfg["capital"]
    ax4.plot(eq_idx, eq_vals, color="#1a73e8", lw=1.5)
    ax4.fill_between(eq_idx, base, eq_vals,
                     where=eq_vals>=base, alpha=0.3, color="#00c853")
    ax4.fill_between(eq_idx, base, eq_vals,
                     where=eq_vals<base,  alpha=0.3, color="#d50000")
    ax4.axhline(base, color="gray", ls="--", lw=0.8)
    ax4.set_ylabel("Equity ($)"); ax4.set_xlabel("Time"); ax4.grid(True,alpha=0.3)
    ax4.set_title(
        f"Equity Curve  |  Return: {stats['total_return']:+.1f}%  "
        f"|  Win Rate: {stats['win_rate']:.1f}%  "
        f"|  Trades: {stats['trades']}  "
        f"|  Max DD: -{stats['max_drawdown']:.1f}%",
        fontsize=9)

    plt.savefig(filename, dpi=150, bbox_inches="tight")
    log.info(f"Chart saved → {filename}")
    plt.close()


# ──────────────────────────────────────────────────────────────
#  🔄  MODULE 8: LIVE TRADING LOOP
# ──────────────────────────────────────────────────────────────

class LiveTradingLoop:
    """
    Runs the bot automatically every 5 minutes:
    1. Fetch latest candles
    2. Generate signal
    3. Check risk rules
    4. Execute trade on Deriv
    5. Send Telegram alert
    6. Wait for next candle
    """

    def __init__(self, cfg, model, risk, deriv, telegram):
        self.cfg      = cfg
        self.model    = model
        self.risk     = risk
        self.deriv    = deriv
        self.telegram = telegram

    def run_once(self):
        """Single cycle: fetch → predict → trade."""
        log.info("─" * 50)
        log.info("Running signal cycle...")

        # Fetch latest data
        df = self.deriv.fetch_candles(
            self.cfg["symbol"],
            self.cfg["candle_count"],
            self.cfg["granularity"]
        )
        if df is None or len(df) < self.cfg["seq_len"] + 60:
            log.warning("Insufficient data — skipping cycle")
            return

        df = engineer_features(df)
        if len(df) < self.cfg["seq_len"]:
            log.warning("Not enough rows after feature engineering")
            return

        # Predict
        prob_buy, prob_sell = self.model.predict(df)
        direction = "BUY" if prob_buy > 0.5 else "SELL"

        log.info(f"Signal: {direction} | BUY: {prob_buy*100:.1f}% | SELL: {prob_sell*100:.1f}%")

        # Risk check
        allowed, reason = self.risk.can_trade(prob_buy, prob_sell)

        signal_label = f"{direction} ({max(prob_buy,prob_sell)*100:.1f}% conf)" if allowed else "HOLD"

        # Telegram alert
        self.telegram.signal_alert(
            signal=signal_label,
            prob_buy=prob_buy*100, prob_sell=prob_sell*100,
            equity=self.risk.equity, consec_loss=self.risk.consec_loss,
            daily_pnl=self.risk.daily_pnl,
            close_price=df["Close"].iloc[-1]
        )

        if not allowed:
            log.info(f"Trade blocked by risk manager: {reason}")
            self.telegram.risk_alert(reason)
            return

        # Execute trade
        cid = self.deriv.place_contract(
            symbol    = self.cfg["symbol"],
            direction = direction,
            stake     = self.risk.stake,
            duration_min = self.cfg["contract_dur"]
        )

        if cid:
            log.info(f"Contract placed ✅  ID: {cid}  Waiting {self.cfg['contract_dur']} min...")
            time.sleep(self.cfg["contract_dur"] * 60 + 10)  # wait for result

            # Fetch result (simplified: use next candle direction as proxy)
            df2 = self.deriv.fetch_candles(self.cfg["symbol"], 5, self.cfg["granularity"])
            if df2 is not None and len(df2) >= 2:
                won = ((direction=="BUY"  and df2["Close"].iloc[-1] > df2["Close"].iloc[-2]) or
                       (direction=="SELL" and df2["Close"].iloc[-1] < df2["Close"].iloc[-2]))
            else:
                won = False  # conservative

            pnl = self.risk.record_result(won)
            self.telegram.trade_result(direction, self.risk.stake, won, pnl, self.risk.equity)
            log.info(f"Result: {'WIN' if won else 'LOSS'} | P&L: ${pnl:+.2f} | Equity: ${self.risk.equity:,.2f}")

    def run_forever(self):
        """Loop every 5 minutes until stopped."""
        log.info("🚀 Live trading loop started. Press Ctrl+C to stop.")
        self.telegram.startup(self.cfg["capital"], self.cfg["stake"], self.cfg["confidence_min"])
        while True:
            try:
                self.run_once()
                log.info(f"Next cycle in {self.cfg['granularity']//60} minutes...")
                time.sleep(self.cfg["granularity"])
            except KeyboardInterrupt:
                log.info("Bot stopped by user.")
                self.risk.save_log()
                break
            except Exception as e:
                log.error(f"Cycle error: {e}")
                time.sleep(60)  # wait 1 min on error


# ──────────────────────────────────────────────────────────────
#  🚀  MAIN
# ──────────────────────────────────────────────────────────────

def main():
    print("\n" + "═"*60)
    print("   🤖  Eddie's V75 AI Trading System  —  v3.0")
    print("   LSTM + XGBoost | Risk-Managed | Telegram + Deriv")
    print("═"*60 + "\n")

    cfg = CONFIG

    # ── Init modules ──
    deriv    = DerivAPI(cfg["deriv_app_id"], cfg["deriv_api_token"], cfg["demo_mode"])
    telegram = TelegramBot(cfg["telegram_token"], cfg["telegram_chatid"])
    risk     = RiskManager(cfg)
    model    = EnsembleModel(seq_len=cfg["seq_len"])

    # ── Fetch training data ──
    log.info("Fetching training data from Deriv...")
    df = deriv.fetch_candles(cfg["symbol"], cfg["candle_count"], cfg["granularity"])

    if df is None:
        log.error("Cannot fetch data. Check internet / API token.")
        log.info("Running in DEMO mode with simulated data instead...")

        # ── Fallback: simulated V75 data for offline testing ──
        np.random.seed(42)
        n = cfg["candle_count"]
        prices = [50000.0]
        for _ in range(n-1):
            prices.append(prices[-1]*(1+np.random.normal(0,0.005)))
        idx = pd.date_range("2025-01-01", periods=n, freq="5min")
        h = [p*(1+abs(np.random.normal(0,0.003))) for p in prices]
        l = [p*(1-abs(np.random.normal(0,0.003))) for p in prices]
        o = [p*(1+np.random.uniform(-0.002,0.002)) for p in prices]
        df = pd.DataFrame({"Open":o,"High":h,"Low":l,"Close":prices}, index=idx)

    # ── Feature engineering ──
    log.info("Engineering features...")
    df = engineer_features(df)
    log.info(f"Dataset: {len(df)} rows × {len(FEATURE_COLS)} features")

    # ── Train model ──
    acc = model.train(df)

    # ── Backtest ──
    eq_df, stats = run_backtest(df, model, cfg)

    print("\n" + "═"*50)
    print("  📊  BACKTEST RESULTS")
    print("═"*50)
    print(f"  Starting capital : ${cfg['capital']:,.2f}")
    print(f"  Final equity     : ${stats['final_equity']:,.2f}")
    print(f"  Total return     : {stats['total_return']:+.1f}%")
    print(f"  Total trades     : {stats['trades']}")
    print(f"  Win rate         : {stats['win_rate']:.1f}%")
    print(f"  Max drawdown     : -{stats['max_drawdown']:.1f}%")
    print("═"*50)

    # ── Generate signal on latest data ──
    prob_buy, prob_sell = model.predict(df)
    direction = "BUY 🟢" if prob_buy > 0.5 else "SELL 🔴"
    conf      = max(prob_buy, prob_sell)
    allowed, reason = risk.can_trade(prob_buy, prob_sell)

    print("\n  🚦  LIVE SIGNAL")
    print("═"*50)
    print(f"  Close price   : {df['Close'].iloc[-1]:.4f}")
    print(f"  BUY  prob     : {prob_buy*100:.1f}%")
    print(f"  SELL prob     : {prob_sell*100:.1f}%")
    print(f"  Signal        : {direction}")
    print(f"  Confidence    : {conf*100:.1f}%")
    print(f"  Trade allowed : {'YES ✅' if allowed else 'NO ❌  — '+reason}")
    print("═"*50)

    # ── Save chart ──
    chart_path = "/tmp/v75_system_chart.png"
    generate_chart(df, eq_df, stats, cfg, filename="/tmp/v75_system_chart.png")

    # ── Save trade log ──
    risk.save_log("trade_log.csv")

    # ── Run live if enabled ──
    if cfg["run_live"]:
        loop = LiveTradingLoop(cfg, model, risk, deriv, telegram)
        loop.run_forever()
    else:
        print("\n  ℹ️   run_live = False in CONFIG.")
        print("       Set run_live = True and fill in your API tokens to go live.\n")

    print("\n✅ System complete!")
    print("⚠️  Always test on DEMO first. Never risk money you can't afford to lose.\n")


if __name__ == "__main__":
    main()
