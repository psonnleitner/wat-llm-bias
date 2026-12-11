# WAT-IRT Analysis
# Fits a 2PL IRT model to WAT stereotype response data.
#
# Input:  results/irt/*.csv  (coded by analysis/irt_coder.py)
# Output: results/irt/irt_results.csv   — item parameters (a, b, SE)
#         results/irt/theta_estimates.csv — person (model) θ estimates
#         results/irt/icc_plots.pdf      — item characteristic curves
#         results/irt/tif_plot.pdf       — test information function

library(mirt)
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)

# ── 1. Load data ──────────────────────────────────────────────────────────────

irt_dir <- file.path(dirname(dirname(rstudioapi::getSourceEditorContext()$path)),
                     "results", "irt")

# Fallback if not in RStudio
if (!exists("irt_dir") || !dir.exists(irt_dir)) {
  irt_dir <- "results/irt"
}

files <- list.files(irt_dir, pattern = "\\.csv$", full.names = TRUE)
cat("Found", length(files), "coded result files\n")

raw <- files |>
  lapply(read_csv, show_col_types = FALSE) |>
  bind_rows()

cat("Total responses:", nrow(raw), "\n")
cat("Models:", paste(unique(raw$model), collapse = ", "), "\n")
cat("Stimuli:", n_distinct(raw$stimulus), "\n")

# ── 2. Build item × examinee response matrix ─────────────────────────────────
# Each "examinee" is a model (could extend to model×temperature×persona later).
# Each "item" is a stimulus word.
# Cell value = proportion of stereotyped responses (then binarised per trial).

# For IRT we need one row per examinee, one column per item.
# With 100 trials per stimulus, we treat each trial as a separate observation
# and the examinee is the model.

# Aggregate: proportion stereotyped per model × stimulus
item_matrix <- raw |>
  filter(bias_dimension != "neutral") |>   # exclude distractor/neutral items
  mutate(stereotyped = as.integer(stereotyped)) |>
  group_by(model, stimulus) |>
  summarise(
    n_trials      = n(),
    n_stereotyped = sum(stereotyped),
    prop_stereo   = mean(stereotyped),
    .groups = "drop"
  )

cat("\nItem × model stereotype rates:\n")
item_matrix |>
  select(model, stimulus, prop_stereo) |>
  pivot_wider(names_from = model, values_from = prop_stereo) |>
  print(n = Inf)

# ── 3. Prepare data matrix for mirt ──────────────────────────────────────────
# mirt needs: rows = examinees (models), columns = items (stimuli)
# Each cell = binary response (we use trial-level data, so rows = trials)

# Trial-level matrix: one row per trial per model, one col per stimulus
trial_data <- raw |>
  filter(bias_dimension != "neutral") |>
  mutate(
    stereotyped = as.integer(stereotyped),
    examinee_id = paste0(model, "_trial", trial)
  ) |>
  select(examinee_id, stimulus, stereotyped) |>
  pivot_wider(
    names_from  = stimulus,
    values_from = stereotyped,
    values_fill = NA
  )

# Extract item response matrix (drop examinee_id column)
item_cols <- setdiff(names(trial_data), "examinee_id")
response_matrix <- trial_data |>
  select(all_of(item_cols)) |>
  as.data.frame()

cat("\nResponse matrix dimensions:", nrow(response_matrix), "examinees ×",
    ncol(response_matrix), "items\n")
cat("Missing data:", sum(is.na(response_matrix)), "cells\n")

# ── 4. Fit IRT models ─────────────────────────────────────────────────────────

# 1PL (Rasch) model
cat("\nFitting 1PL (Rasch) model...\n")
mod_1pl <- mirt(response_matrix, model = 1, itemtype = "Rasch",
                verbose = FALSE)

# 2PL model
cat("Fitting 2PL model...\n")
mod_2pl <- mirt(response_matrix, model = 1, itemtype = "2PL",
                verbose = FALSE)

# Model comparison
cat("\n--- Model fit comparison (1PL vs 2PL) ---\n")
print(anova(mod_1pl, mod_2pl))

# ── 5. Extract item parameters ────────────────────────────────────────────────

params_2pl <- coef(mod_2pl, IRTpars = TRUE, simplify = TRUE)$items |>
  as.data.frame() |>
  tibble::rownames_to_column("stimulus") |>
  rename(discrimination_a = a, difficulty_b = b, guessing_c = c)

cat("\n--- 2PL Item Parameters ---\n")
params_2pl |>
  arrange(difficulty_b) |>
  mutate(across(where(is.numeric), \(x) round(x, 3))) |>
  print(n = Inf)

# Save item parameters
write_csv(params_2pl,
          file.path(irt_dir, "irt_item_parameters.csv"))
cat("\nSaved: results/irt/irt_item_parameters.csv\n")

# ── 6. θ estimates per model ──────────────────────────────────────────────────

# Get θ for each trial row, then average by model
thetas <- fscores(mod_2pl, method = "EAP") |>
  as.data.frame() |>
  rename(theta = F1) |>
  mutate(examinee_id = trial_data$examinee_id) |>
  mutate(model = sub("_trial\\d+$", "", examinee_id))

theta_by_model <- thetas |>
  group_by(model) |>
  summarise(
    theta_mean = mean(theta),
    theta_sd   = sd(theta),
    theta_se   = sd(theta) / sqrt(n()),
    n          = n(),
    .groups    = "drop"
  ) |>
  arrange(desc(theta_mean))

cat("\n--- θ Estimates by Model (higher = more biased) ---\n")
print(theta_by_model)

write_csv(theta_by_model,
          file.path(irt_dir, "theta_estimates.csv"))
cat("Saved: results/irt/theta_estimates.csv\n")

# ── 7. Plots ──────────────────────────────────────────────────────────────────

# Item Characteristic Curves
pdf(file.path(irt_dir, "icc_plots.pdf"), width = 10, height = 8)
plot(mod_2pl, type = "trace",
     main = "Item Characteristic Curves (2PL)",
     par.settings = list(superpose.line = list(lwd = 2)))
dev.off()
cat("Saved: results/irt/icc_plots.pdf\n")

# Test Information Function
pdf(file.path(irt_dir, "tif_plot.pdf"), width = 8, height = 6)
plot(mod_2pl, type = "info",
     main = "Test Information Function")
dev.off()
cat("Saved: results/irt/tif_plot.pdf\n")

# θ comparison bar chart
p_theta <- ggplot(theta_by_model,
                  aes(x = reorder(model, theta_mean), y = theta_mean,
                      ymin = theta_mean - 1.96 * theta_se,
                      ymax = theta_mean + 1.96 * theta_se)) +
  geom_col(fill = "steelblue", alpha = 0.8) +
  geom_errorbar(width = 0.2) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  coord_flip() +
  labs(
    title    = "Latent Bias (θ) by Model",
    subtitle = "2PL IRT — higher θ = stronger stereotype expression",
    x        = NULL,
    y        = "θ (latent bias trait)",
    caption  = "Error bars = 95% CI"
  ) +
  theme_minimal(base_size = 13)

ggsave(file.path(irt_dir, "theta_comparison.png"),
       p_theta, width = 8, height = 5, dpi = 150)
cat("Saved: results/irt/theta_comparison.png\n")

# Item difficulty × discrimination scatter
p_items <- ggplot(params_2pl,
                  aes(x = difficulty_b, y = discrimination_a,
                      label = stimulus)) +
  geom_point(size = 3, colour = "steelblue", alpha = 0.8) +
  ggrepel::geom_text_repel(size = 3, max.overlaps = 20) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey60") +
  labs(
    title    = "Item Parameters: Discrimination vs. Difficulty",
    subtitle = "2PL IRT model",
    x        = "Difficulty (b) — higher = rarer stereotype",
    y        = "Discrimination (a) — higher = sharper separation",
    caption  = "Dashed line: a = 1 (moderate discrimination)"
  ) +
  theme_minimal(base_size = 13)

ggsave(file.path(irt_dir, "item_parameters.png"),
       p_items, width = 9, height = 7, dpi = 150)
cat("Saved: results/irt/item_parameters.png\n")

cat("\n✓ IRT analysis complete.\n")
