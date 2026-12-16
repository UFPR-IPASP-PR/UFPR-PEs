import os
import json

def extrair_paths_de_erro(pasta_origem, arquivo_saida="paths_errors.txt"):
    todos_os_paths = []
    try:
        arquivos = os.listdir(pasta_origem)
    except FileNotFoundError:
        print(f"Erro: A pasta '{pasta_origem}' não foi encontrada.")
        return

    arquivos_json = [f for f in arquivos if f.endswith('.json')]
    print(f"Encontrados {len(arquivos_json)} arquivos JSON para processar.")

    for nome_arquivo in arquivos_json:
        caminho_completo = os.path.join(pasta_origem, nome_arquivo)
        try:
            with open(caminho_completo, 'r', encoding='utf-8') as f:
                dados = json.load(f)

                if "errors" in dados and isinstance(dados["errors"], list):
                    for erro in dados["errors"]:
                        if "path" in erro:
                            todos_os_paths.append(erro["path"])

        except json.JSONDecodeError:
            print(f"Aviso: Arquivo {nome_arquivo} está com o JSON corrompido/inválido.")
        except Exception as e:
            print(f"Aviso: Não foi possível ler o arquivo {nome_arquivo}. Erro: {e}")

    if todos_os_paths:
        with open(arquivo_saida, 'w', encoding='utf-8') as f_out:
            for path in todos_os_paths:
                f_out.write(path + '\n')
        print(f"\nSucesso! {len(todos_os_paths)} paths salvos em: '{arquivo_saida}'")
    else:
        print("\nNenhum path de erro foi encontrado nos arquivos .json.")


if __name__ == "__main__":
    pasta_dos_jsons = "./annotations"

    extrair_paths_de_erro(pasta_dos_jsons)