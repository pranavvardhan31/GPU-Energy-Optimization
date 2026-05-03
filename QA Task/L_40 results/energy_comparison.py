import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

LOG_DIR = "Qwen3.5-9B"
PLOT_OUTPUT = f"{LOG_DIR}/emissions_comparison_plot.png"

# --- LOAD FILES ---
try:
    df_en = pd.read_csv(f"{LOG_DIR}/emissions_en.csv")
    df_hi = pd.read_csv(f"{LOG_DIR}/emissions_hi.csv")
    df_te = pd.read_csv(f"{LOG_DIR}/emissions_te.csv")

    zeus_en = pd.read_csv(f"{LOG_DIR}/zeus_en.csv")
    zeus_hi = pd.read_csv(f"{LOG_DIR}/zeus_hi.csv")
    zeus_te = pd.read_csv(f"{LOG_DIR}/zeus_te.csv")

except FileNotFoundError as e:
    print(f"Error loading files: {e}")
    exit()

# --- AGGREGATE CODECARBON ---
def aggregate_emissions(df):
    return {
        "duration": df["duration"].sum(),
        "energy_consumed": df["energy_consumed"].sum(),
        "gpu_energy": df["gpu_energy"].sum(),
        "emissions": df["emissions"].sum(),
        "gpu_power": df["gpu_power"].mean(),
        "cpu_power": df["cpu_power"].mean(),
        "gpu_utilization": df["gpu_utilization_percent"].mean(),
        "cpu_utilization": df["cpu_utilization_percent"].mean(),
    }

# --- AGGREGATE ZEUS ---
def aggregate_zeus(df):
    return {
        "zeus_energy_kwh": df["total_energy_joules"].sum() / 3.6e6,
        "zeus_time": df["time_seconds"].sum()
    }

agg_en = aggregate_emissions(df_en)
agg_hi = aggregate_emissions(df_hi)
agg_te = aggregate_emissions(df_te)

zeus_agg_en = aggregate_zeus(zeus_en)
zeus_agg_hi = aggregate_zeus(zeus_hi)
zeus_agg_te = aggregate_zeus(zeus_te)

# --- COMPARISON TABLE ---
metrics_table = {
    "Metric": [
        "Total Duration (Seconds) [CodeCarbon]",
        "Total Energy (kWh) [CodeCarbon]",
        "Total GPU Energy (kWh)",
        "Total Emissions (kg CO₂)",
        "Avg GPU Power (W)",
        "Avg CPU Power (W)",
        "Avg GPU Utilization (%)",
        "Avg CPU Utilization (%)",
        "Total Energy (kWh) [Zeus]",
        "Total Duration (Seconds) [Zeus]"
    ],
    "English": [
        round(agg_en["duration"], 2),
        round(agg_en["energy_consumed"], 4),
        round(agg_en["gpu_energy"], 4),
        round(agg_en["emissions"], 4),
        round(agg_en["gpu_power"], 2),
        round(agg_en["cpu_power"], 2),
        f"{round(agg_en['gpu_utilization'], 2)}%",
        f"{round(agg_en['cpu_utilization'], 2)}%",
        round(zeus_agg_en["zeus_energy_kwh"], 4),
        round(zeus_agg_en["zeus_time"], 2)
    ],
    "Hindi": [
        round(agg_hi["duration"], 2),
        round(agg_hi["energy_consumed"], 4),
        round(agg_hi["gpu_energy"], 4),
        round(agg_hi["emissions"], 4),
        round(agg_hi["gpu_power"], 2),
        round(agg_hi["cpu_power"], 2),
        f"{round(agg_hi['gpu_utilization'], 2)}%",
        f"{round(agg_hi['cpu_utilization'], 2)}%",
        round(zeus_agg_hi["zeus_energy_kwh"], 4),
        round(zeus_agg_hi["zeus_time"], 2)
    ],
    "Telugu": [
        round(agg_te["duration"], 2),
        round(agg_te["energy_consumed"], 4),
        round(agg_te["gpu_energy"], 4),
        round(agg_te["emissions"], 4),
        round(agg_te["gpu_power"], 2),
        round(agg_te["cpu_power"], 2),
        f"{round(agg_te['gpu_utilization'], 2)}%",
        f"{round(agg_te['cpu_utilization'], 2)}%",
        round(zeus_agg_te["zeus_energy_kwh"], 4),
        round(zeus_agg_te["zeus_time"], 2)
    ]
}

comparison_df = pd.DataFrame(metrics_table)

print("\n" + "="*70)
print(" CODECARBON + ZEUS COMPARISON TABLE")
print("="*70)
print(comparison_df.to_markdown(index=False))
print("="*70 + "\n")

# --- PLOTS ---
languages = ['English', 'Hindi', 'Telugu']
colors = ['#2ca02c', '#ff7f0e', '#d62728']

durations = [agg_en["duration"], agg_hi["duration"], agg_te["duration"]]
emissions = [agg_en["emissions"], agg_hi["emissions"], agg_te["emissions"]]
energies  = [agg_en["energy_consumed"], agg_hi["energy_consumed"], agg_te["energy_consumed"]]
zeus_energies = [
    zeus_agg_en["zeus_energy_kwh"],
    zeus_agg_hi["zeus_energy_kwh"],
    zeus_agg_te["zeus_energy_kwh"]
]

fig, axes = plt.subplots(1, 4, figsize=(20, 6))
fig.suptitle("LLM Cost Comparison (CodeCarbon vs Zeus)", fontsize=18, fontweight='bold')

def add_labels(ax, values, fmt):
    for i, v in enumerate(values):
        ax.text(i, v + max(values)*0.02, fmt.format(v), ha='center', fontweight='bold')

# CodeCarbon Duration
axes[0].bar(languages, durations, color=colors)
axes[0].set_title("Duration (CodeCarbon)")
add_labels(axes[0], durations, "{:.1f}")

# CodeCarbon Energy
axes[1].bar(languages, energies, color=colors)
axes[1].set_title("Energy (kWh - CodeCarbon)")
add_labels(axes[1], energies, "{:.4f}")

# Emissions
axes[2].bar(languages, emissions, color=colors)
axes[2].set_title("CO₂ Emissions (kg)")
add_labels(axes[2], emissions, "{:.4f}")

# Zeus Energy
axes[3].bar(languages, zeus_energies, color=colors)
axes[3].set_title("Energy (kWh - Zeus)")
add_labels(axes[3], zeus_energies, "{:.4f}")

plt.tight_layout()
plt.savefig(PLOT_OUTPUT, dpi=300)
print(f"Saved -> {PLOT_OUTPUT}")

############################################################################################################
############################################################################################################
############################################################################################################

# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# LOG_DIR = "Llama-3.2-3B"
# PLOT_OUTPUT = f"{LOG_DIR}/emissions_comparison_plot.png"

# # --- LOAD FILES ---
# try:
#     df_hi_base = pd.read_csv(f"{LOG_DIR}/emissions_hi.csv")
#     df_hi_align = pd.read_csv(f"{LOG_DIR}/hindi-tuned/emissions_hi_align.csv")
#     df_hi_mean = pd.read_csv(f"{LOG_DIR}/hindi-tuned/emissions_hi_mean.csv")

#     zeus_hi_base = pd.read_csv(f"{LOG_DIR}/zeus_hi.csv")
#     zeus_hi_align = pd.read_csv(f"{LOG_DIR}/hindi-tuned/zeus_hi_align.csv")
#     zeus_hi_mean = pd.read_csv(f"{LOG_DIR}/hindi-tuned/zeus_hi_mean.csv")

# except FileNotFoundError as e:
#     print(f"Error loading files: {e}")
#     exit()

# # --- AGGREGATE CODECARBON ---
# def aggregate_emissions(df):
#     return {
#         "duration": df["duration"].sum(),
#         "energy_consumed": df["energy_consumed"].sum(),
#         "gpu_energy": df["gpu_energy"].sum(),
#         "emissions": df["emissions"].sum(),
#         "gpu_power": df["gpu_power"].mean(),
#         "cpu_power": df["cpu_power"].mean(),
#         "gpu_utilization": df["gpu_utilization_percent"].mean(),
#         "cpu_utilization": df["cpu_utilization_percent"].mean(),
#     }

# # --- AGGREGATE ZEUS ---
# def aggregate_zeus(df):
#     return {
#         "zeus_energy_kwh": df["total_energy_joules"].sum() / 3.6e6,
#         "zeus_time": df["time_seconds"].sum()
#     }

# agg_hi_base = aggregate_emissions(df_hi_base)
# agg_hi_align = aggregate_emissions(df_hi_align)
# agg_hi_mean = aggregate_emissions(df_hi_mean)

# zeus_agg_en = aggregate_zeus(zeus_hi_base)
# zeus_agg_hi = aggregate_zeus(zeus_hi_align)
# zeus_agg_te = aggregate_zeus(zeus_hi_mean)

# # --- COMPARISON TABLE ---
# metrics_table = {
#     "Metric": [
#         "Total Duration (Seconds) [CodeCarbon]",
#         "Total Energy (kWh) [CodeCarbon]",
#         "Total GPU Energy (kWh)",
#         "Total Emissions (kg CO₂)",
#         "Avg GPU Power (W)",
#         "Avg CPU Power (W)",
#         "Avg GPU Utilization (%)",
#         "Avg CPU Utilization (%)",
#         "Total Energy (kWh) [Zeus]",
#         "Total Duration (Seconds) [Zeus]"
#     ],
#     "Baseline": [
#         round(agg_hi_base["duration"], 2),
#         round(agg_hi_base["energy_consumed"], 4),
#         round(agg_hi_base["gpu_energy"], 4),
#         round(agg_hi_base["emissions"], 4),
#         round(agg_hi_base["gpu_power"], 2),
#         round(agg_hi_base["cpu_power"], 2),
#         f"{round(agg_hi_base['gpu_utilization'], 2)}%",
#         f"{round(agg_hi_base['cpu_utilization'], 2)}%",
#         round(zeus_agg_en["zeus_energy_kwh"], 4),
#         round(zeus_agg_en["zeus_time"], 2)
#     ],
#     "Align-Tuned": [
#         round(agg_hi_align["duration"], 2),
#         round(agg_hi_align["energy_consumed"], 4),
#         round(agg_hi_align["gpu_energy"], 4),
#         round(agg_hi_align["emissions"], 4),
#         round(agg_hi_align["gpu_power"], 2),
#         round(agg_hi_align["cpu_power"], 2),
#         f"{round(agg_hi_align['gpu_utilization'], 2)}%",
#         f"{round(agg_hi_align['cpu_utilization'], 2)}%",
#         round(zeus_agg_hi["zeus_energy_kwh"], 4),
#         round(zeus_agg_hi["zeus_time"], 2)
#     ],
#     "Mean-Tuned": [
#         round(agg_hi_mean["duration"], 2),
#         round(agg_hi_mean["energy_consumed"], 4),
#         round(agg_hi_mean["gpu_energy"], 4),
#         round(agg_hi_mean["emissions"], 4),
#         round(agg_hi_mean["gpu_power"], 2),
#         round(agg_hi_mean["cpu_power"], 2),
#         f"{round(agg_hi_mean['gpu_utilization'], 2)}%",
#         f"{round(agg_hi_mean['cpu_utilization'], 2)}%",
#         round(zeus_agg_te["zeus_energy_kwh"], 4),
#         round(zeus_agg_te["zeus_time"], 2)
#     ]
# }

# comparison_df = pd.DataFrame(metrics_table)

# print("\n" + "="*85)
# print(" CODECARBON + ZEUS COMPARISON TABLE")
# print("="*85)
# print(comparison_df.to_markdown(index=False))
# print("="*85 + "\n")

# # --- PLOTS ---
# languages = ['Baseline', 'Align-Tuned', 'Mean-Tuned']
# colors = ['#2ca02c', '#ff7f0e', '#d62728']

# durations = [agg_hi_base["duration"], agg_hi_align["duration"], agg_hi_mean["duration"]]
# emissions = [agg_hi_base["emissions"], agg_hi_align["emissions"], agg_hi_mean["emissions"]]
# energies  = [agg_hi_base["energy_consumed"], agg_hi_align["energy_consumed"], agg_hi_mean["energy_consumed"]]
# zeus_energies = [
#     zeus_agg_en["zeus_energy_kwh"],
#     zeus_agg_hi["zeus_energy_kwh"],
#     zeus_agg_te["zeus_energy_kwh"]
# ]

# fig, axes = plt.subplots(1, 4, figsize=(20, 6))
# fig.suptitle("LLM Cost Comparison (CodeCarbon vs Zeus)", fontsize=18, fontweight='bold')

# def add_labels(ax, values, fmt):
#     for i, v in enumerate(values):
#         ax.text(i, v + max(values)*0.02, fmt.format(v), ha='center', fontweight='bold')

# # CodeCarbon Duration
# axes[0].bar(languages, durations, color=colors)
# axes[0].set_title("Duration (CodeCarbon)")
# add_labels(axes[0], durations, "{:.1f}")

# # CodeCarbon Energy
# axes[1].bar(languages, energies, color=colors)
# axes[1].set_title("Energy (kWh - CodeCarbon)")
# add_labels(axes[1], energies, "{:.4f}")

# # Emissions
# axes[2].bar(languages, emissions, color=colors)
# axes[2].set_title("CO₂ Emissions (kg)")
# add_labels(axes[2], emissions, "{:.4f}")

# # Zeus Energy
# axes[3].bar(languages, zeus_energies, color=colors)
# axes[3].set_title("Energy (kWh - Zeus)")
# add_labels(axes[3], zeus_energies, "{:.4f}")

# plt.tight_layout()
# plt.savefig(PLOT_OUTPUT, dpi=300)
# print(f"Saved -> {PLOT_OUTPUT}")