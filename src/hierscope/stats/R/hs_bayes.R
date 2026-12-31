#!/usr/bin/env Rscript
# hierscope: Bayesian hierarchical model of the group effect with brms, from a JSON spec
# written by rbridge.bayes_test().
#   y ~ group + covariates [+ offset(log(offset))] + (1 | hs_unit) [+ (1 | hs_subunit)]
# Reports, following the Bayesian analysis reporting guidelines (Kruschke 2021):
#   priors used; posterior median, mean, SD, equal-tailed credible interval and
#   probability of direction of each group term; convergence diagnostics (R-hat,
#   bulk/tail ESS, divergent transitions, tree-depth saturation); posterior
#   predictive checks (Bayesian p-values of summary statistics, including the SD of
#   unit means, which checks the hierarchical structure); and a prior sensitivity
#   analysis (alternative priors for the group effect and the random-effect SDs).
# Output: one JSON file plus a CSV of posterior draws of the group term(s).

rlib <- Sys.getenv("HIERSCOPE_RLIB")
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite)
  library(brms)
})

nz <- function(x) !is.null(x) && length(x) > 0 && !is.na(x[1]) && nzchar(as.character(x[1]))
args <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(args[1])
d <- read.csv(spec$data, stringsAsFactors = FALSE)
level <- if (nz(spec$level)) spec$level else 0.95
probs <- c(0.5 - level / 2, 0.5 + level / 2)

y <- d[[spec$response]]
if (nz(spec$transform)) y <- switch(spec$transform, log = log(y), log1p = log1p(y), stop("unknown transform"))
d$hs_y <- y
d <- d[is.finite(d$hs_y), ]
d$hs_unit <- factor(d$hs_unit)
use_sub <- isTRUE(spec$subunit)
if (use_sub) d$hs_subunit <- factor(d$hs_subunit)
d$hs_group <- factor(d$hs_group, levels = spec$group_levels)

fx <- "hs_group"
if (length(spec$covariates) > 0) fx <- paste(c(fx, spec$covariates), collapse = " + ")
if (nz(spec$offset)) fx <- paste0(fx, " + offset(log(", spec$offset, "))")
rand <- "(1 | hs_unit)"
if (isTRUE(spec$unit_by_group)) {
  d$hs_unitgroup <- interaction(d$hs_unit, d$hs_group, drop = TRUE)
  rand <- paste(rand, "+ (1 | hs_unitgroup)")
}
if (use_sub) rand <- paste(rand, "+ (1 | hs_subunit)")
form <- bf(as.formula(paste("hs_y ~", fx, "+", rand)))

fam <- switch(spec$family, gaussian = gaussian(), poisson = poisson(), nbinom2 = negbinomial(),
              binomial = bernoulli(), beta = Beta(), lognormal = lognormal(),
              stop("family not supported: ", spec$family))
identity_link <- spec$family %in% c("gaussian")

# ---------------------------------------------------------------- priors
# group effect: "flat" (brms default, improper uniform) or "weakly" (normal(0, s) with
# s = 2.5 * sd(y) / sd(x) on identity links, 2.5 / sd(x) on log/logit links, as in
# rstanarm's autoscaling) or a number (normal(0, number) on the model scale).
xg <- as.numeric(d$hs_group != levels(d$hs_group)[1])
sdx <- max(sd(xg), 0.1)
auto_scale <- if (identity_link) 2.5 * sd(d$hs_y) / sdx else 2.5 / sdx
b_prior <- function(kind) {
  if (identical(kind, "flat")) return(list(dist = "flat", scale = NA_real_, prior = NULL))
  s <- if (identical(kind, "weakly")) auto_scale else as.numeric(kind)
  list(dist = "normal", scale = s,
       prior = set_prior(sprintf("normal(0, %.6g)", s), class = "b", coef = gcoef))
}
gcoef <- NULL  # set after get_prior() below
# random-effect SDs: brms default half-Student-t(3, 0, s0), with s0 from get_prior()
dp <- get_prior(form, data = d, family = fam)
sd_def <- dp$prior[dp$class == "sd" & dp$group == "" & dp$coef == ""][1]
s0 <- as.numeric(sub(".*,\\s*([0-9.eE+-]+)\\)\\s*$", "\\1", sd_def))
if (!is.finite(s0)) s0 <- 2.5
gcoef <- dp$coef[dp$class == "b" & startsWith(dp$coef, "hs_group")]
sd_prior <- function(mult) set_prior(sprintf("student_t(3, 0, %.6g)", mult * s0), class = "sd")

backend <- if (nz(spec$backend)) spec$backend else "auto"
if (backend == "auto") {
  has_cmdstan <- requireNamespace("cmdstanr", quietly = TRUE) &&
    !is.null(tryCatch(cmdstanr::cmdstan_path(), error = function(e) NULL))
  backend <- if (has_cmdstan) "cmdstanr" else "rstan"
}

fit_brm <- function(bp, sd_mult, seed) {
  pri <- sd_prior(sd_mult)
  if (!is.null(bp$prior)) pri <- c(pri, bp$prior)
  warn <- character(0)
  m <- withCallingHandlers(
    brm(form, data = d, family = fam, prior = pri, chains = spec$chains, iter = spec$iter,
        warmup = spec$warmup, cores = spec$cores, seed = seed, refresh = 0, silent = 2,
        control = list(adapt_delta = spec$adapt_delta, max_treedepth = spec$max_treedepth),
        backend = backend),
    warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") })
  list(m = m, warn = unique(warn))
}

gterms <- function(m) grep("^b_hs_group", variables(m), value = TRUE)

summ_terms <- function(m) {
  dr <- as_draws_df(m)
  lapply(gterms(m), function(v) {
    x <- dr[[v]]
    q <- quantile(x, probs, names = FALSE)
    list(term = sub("^b_", "", v), median = median(x), mean = mean(x), sd = sd(x), lo = q[1], hi = q[2],
         p_positive = mean(x > 0), pd = max(mean(x > 0), mean(x < 0)))
  })
}

diagnose <- function(m) {
  sm <- posterior::summarise_draws(as_draws_array(m), "rhat", "ess_bulk", "ess_tail")
  sm <- sm[!grepl("^(lp__|lprior|r_|z_)", sm$variable), ]
  np <- nuts_params(m)
  list(rhat_max = max(sm$rhat, na.rm = TRUE), ess_bulk_min = min(sm$ess_bulk, na.rm = TRUE),
       ess_tail_min = min(sm$ess_tail, na.rm = TRUE),
       divergences = sum(np$Value[np$Parameter == "divergent__"]),
       treedepth_hits = sum(np$Value[np$Parameter == "treedepth__"] >= spec$max_treedepth),
       n_draws = ndraws(m))
}

ppc <- function(m) {
  yr <- posterior_predict(m, ndraws = min(1000, ndraws(m)))
  obs <- d$hs_y
  u <- d$hs_unit
  if (spec$family == "binomial") {
    # 0/1 outcomes: the SD and maximum are fixed by the mean, so only the mean and the
    # between-unit variation are informative
    stat <- list(mean = function(v) mean(v), `sd of unit means` = function(v) sd(tapply(v, u, mean)))
  } else {
    stat <- list(mean = function(v) mean(v), sd = function(v) sd(v),
                 `sd of unit means` = function(v) sd(tapply(v, u, mean)),
                 max = function(v) max(v))
    if (!identity_link && all(obs == round(obs))) stat[["share of zeros"]] <- function(v) mean(v == 0)
  }
  lapply(names(stat), function(k) {
    f <- stat[[k]]
    t_obs <- f(obs)
    t_rep <- apply(yr, 1, f)
    q <- quantile(t_rep, c(0.025, 0.975), names = FALSE)
    list(statistic = k, observed = t_obs, pred_median = median(t_rep), pred_lo = q[1], pred_hi = q[2],
         ppp = mean(t_rep > t_obs) + 0.5 * mean(t_rep == t_obs))  # mid-p: ties (discrete statistics) count half
  })
}

main_kind <- if (nz(spec$prior)) spec$prior else "flat"
bp <- b_prior(main_kind)
f0 <- fit_brm(bp, 1, spec$seed)
m <- f0$m
draws <- as_draws_df(m)[, gterms(m), drop = FALSE]
write.csv(as.data.frame(draws), spec$draws, row.names = FALSE)

out <- list(
  formula = paste(deparse(form$formula), collapse = ""),
  family = spec$family,
  n = nrow(d), n_units = nlevels(d$hs_unit), n_subunits = if (use_sub) nlevels(d$hs_subunit) else NA,
  prior_b = list(dist = bp$dist, scale = bp$scale, kind = main_kind),
  prior_sd = sprintf("student_t(3, 0, %.4g)", s0),
  prior_intercept = dp$prior[dp$class == "Intercept"][1],
  terms = summ_terms(m),
  diagnostics = diagnose(m),
  warnings = f0$warn,
  ppc = ppc(m),
  versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                  brms = as.character(packageVersion("brms")),
                  backend = backend,
                  stan = tryCatch(if (backend == "cmdstanr") as.character(cmdstanr::cmdstan_version())
                                  else as.character(rstan::stan_version()), error = function(e) NA))
)

# ---------------------------------------------------------------- prior sensitivity
if (isTRUE(spec$sensitivity)) {
  alt_b <- if (identical(main_kind, "flat")) "weakly" else "flat"
  variants <- list(
    list(label = paste0("group effect prior: ", alt_b), b = b_prior(alt_b), sd = 1),
    list(label = "random-effect SD prior scale x 0.25", b = bp, sd = 0.25),
    list(label = "random-effect SD prior scale x 4", b = bp, sd = 4)
  )
  out$sensitivity <- lapply(variants, function(v) {
    r <- tryCatch({
      f <- fit_brm(v$b, v$sd, spec$seed + 1)
      t1 <- summ_terms(f$m)[[1]]
      dg <- diagnose(f$m)
      list(label = v$label, term = t1$term, median = t1$median, lo = t1$lo, hi = t1$hi, pd = t1$pd,
           rhat_max = dg$rhat_max, divergences = dg$divergences)
    }, error = function(e) list(label = v$label, error = conditionMessage(e)))
    r
  })
}

write_json(out, spec$out, auto_unbox = TRUE, digits = NA, na = "null")
