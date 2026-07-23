import os
import glob
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Verificador de Anotações Incompletas no Dataset FER')
    parser.add_argument('--fer_dir', required=True, help='Caminho base para os datasets FER (ex: pasta polo/)')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"[INFO] Iniciando varredura profunda em: {args.fer_dir}...\n")
    
    txt_files = glob.glob(os.path.join(args.fer_dir, '**/*.txt'), recursive=True)
    
    # Dicionário de métricas globais
    stats = {
        'total_arquivos': 0,
        'rostos_totais': 0,
        'rostos_perfeitos': 0,
        'falta_landmark': 0,
        'falta_pose': 0,
        'arquivos_incompletos': 0
    }
    
    for txt_path in txt_files:
        # Ignora arquivos de texto auxiliares
        if os.path.basename(txt_path) in ['classes.txt', 'readme.txt', 'README.txt']:
            continue
            
        stats['total_arquivos'] += 1
        arquivo_incompleto = False
        
        with open(txt_path, 'r') as f:
            for line in f:
                face_data = [float(x) for x in line.strip().split()]
                if not face_data: 
                    continue
                    
                stats['rostos_totais'] += 1
                
                tem_landmark = True
                tem_pose = True
                
                # 1. Checa Landmarks 
                # (O padrão YOLO MOS exige pelo menos 15 colunas para ter landmarks. E eles devem ser > 0)
                if len(face_data) >= 15:
                    for i in range(5):
                        lm_x = face_data[5 + (i * 2)]
                        lm_y = face_data[6 + (i * 2)]
                        if lm_x <= 0 or lm_y <= 0:
                            tem_landmark = False
                            break
                else:
                    tem_landmark = False
                    
                # 2. Checa Headpose 
                # (O padrão YOLO MOS exige pelo menos 18 colunas para ter pitch, yaw, roll)
                if len(face_data) < 18:
                    tem_pose = False
                    
                # Atualiza as estatísticas individuais do rosto
                if not tem_landmark:
                    stats['falta_landmark'] += 1
                if not tem_pose:
                    stats['falta_pose'] += 1
                    
                # Se faltar qualquer uma das duas coisas, o arquivo inteiro é marcado como problemático
                if not tem_landmark or not tem_pose:
                    arquivo_incompleto = True
                else:
                    stats['rostos_perfeitos'] += 1
                    
        if arquivo_incompleto:
            stats['arquivos_incompletos'] += 1

    # Cálculo da retenção de dados
    arquivos_validos = stats['total_arquivos'] - stats['arquivos_incompletos']
    if stats['total_arquivos'] > 0:
        porcentagem_util = (arquivos_validos / stats['total_arquivos']) * 100
    else:
        porcentagem_util = 0.0

    # Exibição do Relatório
    print("="*55)
    print("      RELATÓRIO DE ANOTAÇÕES DO DATASET FER ")
    print("="*55)
    print(f"Total de Arquivos TXT Lidos : {stats['total_arquivos']}")
    print(f"Total de Rostos Anotados    : {stats['rostos_totais']}")
    print("-" * 55)
    print(f"Rostos PERFEITOS (Com tudo): {stats['rostos_perfeitos']}")
    print(f"Rostos SEM Landmarks       : {stats['falta_landmark']}")
    print(f"Rostos SEM Headpose (Pose) : {stats['falta_pose']}")
    print("-" * 55)
    print(f"Imagens (arquivos) incompletos  : {stats['arquivos_incompletos']}")
    print(f"Imagens 100% prontas para uso   : {arquivos_validos} ({porcentagem_util:.2f}%)")
    print("="*55)

if __name__ == '__main__':
    main()
