import argparse
import re
import matplotlib.pyplot as plt
import numpy as np

def parse_training_log(log_path):
    # Regex para capturar os batches individuais
    batch_pattern = re.compile(r"Epoch \[(\d+)/\d+\] \| Batch \[(\d+)/\d+\] \| Loss: ([\d\.\-e]+|nan|inf) \| OFS Ratio: ([\d\.]+)")
    
    # Regex para capturar o resumo da epoca
    epoch_pattern = re.compile(r"Avg Loss: ([\d\.\-e]+|nan|inf) \| Cls: ([\d\.\-e]+|nan|inf) \| Box: ([\d\.\-e]+|nan|inf) \| Ldm: ([\d\.\-e]+|nan|inf) \| Pose: ([\d\.\-e]+|nan|inf) \| FER: ([\d\.\-e]+|nan|inf)")

    epochs = []
    losses_dict = {'Total': [], 'Cls': [], 'Box': [], 'Ldm': [], 'Pose': [], 'FER': []}
    batch_losses = []

    print(f"Lendo o arquivo: {log_path}...")
    
    with open(log_path, 'r', encoding='utf-8') as file_handler:
        lines = file_handler.readlines()

    current_epoch = 1
    for line in lines:
        line_clean = line.strip()
        
        # 1. Analise granular por Batch
        batch_match = batch_pattern.search(line_clean)
        if batch_match:
            epoch_idx = int(batch_match.group(1))
            batch_idx = int(batch_match.group(2))
            loss_str = batch_match.group(3).lower()
            
            if loss_str in ['nan', 'inf']:
                print(f"[🔥 ALERTA CRITICO] Colapso de Loss detectado na Epoca {epoch_idx}, Batch {batch_idx}!")
                batch_losses.append(np.nan)
            else:
                batch_losses.append(float(loss_str))

        # 2. Analise macro por Epoca
        epoch_match = epoch_pattern.search(line_clean)
        if epoch_match:
            epochs.append(current_epoch)
            
            # Funcao auxiliar para lidar com NaNs no summary
            def parse_metric(val):
                return np.nan if val.lower() in ['nan', 'inf'] else float(val)

            losses_dict['Total'].append(parse_metric(epoch_match.group(1)))
            losses_dict['Cls'].append(parse_metric(epoch_match.group(2)))
            losses_dict['Box'].append(parse_metric(epoch_match.group(3)))
            losses_dict['Ldm'].append(parse_metric(epoch_match.group(4)))
            losses_dict['Pose'].append(parse_metric(epoch_match.group(5)))
            losses_dict['FER'].append(parse_metric(epoch_match.group(6)))
            current_epoch += 1

    if not batch_losses:
        print("[AVISO] Nenhum dado de batch encontrado. Verifique o padrao do seu log.")
        return

    # === Plotando os Resultados ===
    if not epochs:
        print("[AVISO] Resumo de epocas nao encontrado. Plotando apenas a loss por iteracao...")
        plt.figure(figsize=(15, 5))
        plt.plot(batch_losses, label='Batch Loss', color='red', alpha=0.8, linewidth=1)
        plt.title('Evolucao da Loss por Iteracao (Granular)')
        plt.xlabel('Iteracoes Totais')
        plt.ylabel('Loss (escala log)')
        plt.yscale('log') # Escala logaritmica para lidar com as variacoes extremas
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
    else:
        plt.figure(figsize=(15, 10))

        # Subplot 1: Loss Total por Iteracao
        plt.subplot(2, 1, 1)
        plt.plot(batch_losses, label='Batch Loss', color='gray', alpha=0.5, linewidth=0.5)
        plt.title('Evolucao da Loss por Iteracao (Granular)')
        plt.xlabel('Iteracoes Totais')
        plt.ylabel('Loss (escala log)')
        plt.yscale('log')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()

        # Subplot 2: Componentes da Loss por Epoca
        plt.subplot(2, 1, 2)
        plt.plot(epochs, losses_dict['Total'], label='Avg Total', color='black', linewidth=2)
        plt.plot(epochs, losses_dict['Cls'], label='Cls', linestyle='--')
        plt.plot(epochs, losses_dict['Box'], label='Box', linestyle='--')
        plt.plot(epochs, losses_dict['Ldm'], label='Landmark', linestyle='--')
        plt.plot(epochs, losses_dict['Pose'], label='Pose', linestyle='--')
        plt.plot(epochs, losses_dict['FER'], label='FER', linestyle='-.', color='red', linewidth=2)
        
        plt.title('Componentes da Loss por Epoca')
        plt.xlabel('Epocas')
        plt.ylabel('Loss Media')
        plt.yscale('log')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()

    plt.tight_layout()
    save_path = 'grafico_loss_debug.png'
    plt.savefig(save_path, dpi=300)
    print(f"Grafico salvo como '{save_path}'.")
    plt.show()

if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description='Parse and plot training logs.')
    arg_parser.add_argument('--log', type=str, default='../log.log', help='Caminho para o arquivo de log')
    parsed_args = arg_parser.parse_args()
    
    parse_training_log(parsed_args.log)
