import pandas as pd
import logging
from collections import defaultdict
from typing import Dict, Iterable, List

class DeterministicAuthInjector:
    """
    V2.0 - Arquitectura Greenfield (Hoja en Blanco).
    Inyecta autorizaciones a los roles matemáticos basándose ESTRICTAMENTE 
    en el diccionario SU24 (USOBX/USOBT), eliminando el consenso probabilístico histórico.
    """
    def __init__(self, org_fields_standard: Iterable[str] | None = None):
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Lista de campos que SAP considera Organizativos por defecto
        self.org_fields_standard = [str(x).upper() for x in (org_fields_standard or ['BUKRS', 'WERKS', 'EKORG', 'VKORG', 'GSBER', 'PRCTR'])]

    def build_technical_roles(self, roles_tcodes_dict: Dict[str, Iterable[str]], su24_dict: Dict[str, Dict[str, List[Dict[str, str]]]]):
        """
        Construye la matriz AGR_1251 teórica cruzando los T-Codes del rol con la SU24.
        
        Args:
            roles_tcodes_dict (dict): { 'ROLE_ID': ['FB01', 'ME21N', ...] }
            su24_dict (dict): Diccionario generado por el preprocessor.py
            
        Returns:
            pd.DataFrame: DataFrame equivalente a la nueva tabla AGR_1251 pura.
        """
        self.logger.info("Iniciando inyección determinista de autorizaciones (Motor SU24)...")
        
        agr_1251_rows = []
        
        # Iteramos sobre cada Rol generado por el algoritmo FCA/Set Cover
        for role_id, tcodes in roles_tcodes_dict.items():
            # Usamos un diccionario anidado para consolidar colisiones lógicas
            # role_auths[OBJECT][FIELD] = set(valores)
            role_auths = defaultdict(lambda: defaultdict(set))
            
            for tcode in tcodes:
                # Si la transacción existe en la SU24, extraemos sus reglas
                if tcode in su24_dict:
                    for obj, fields_list in su24_dict[tcode].items():
                        for field_data in fields_list:
                            field_name = field_data.get('FIELD')
                            low_val = field_data.get('LOW')
                            
                            # Filtramos nulos o vacíos
                            if pd.isna(field_name) or pd.isna(low_val):
                                continue
                                
                            # Limpieza de valores (SAP a veces guarda espacios extra)
                            field_name = str(field_name).strip().upper()
                            low_val = str(low_val).strip()
                            
                            # Inyectamos variables para Niveles Organizativos
                            if field_name in self.org_fields_standard or low_val.startswith('$'):
                                low_val = f"${field_name}" # Ej: $BUKRS
                                
                            # Unión de conjuntos (evita duplicados si 2 T-Codes piden lo mismo)
                            role_auths[obj][field_name].add(low_val)
            
            # Guardamos también transacción como S_TCODE para trazabilidad SAP.
            for tx in sorted({str(t).strip().upper() for t in tcodes if str(t).strip()}):
                role_auths["S_TCODE"]["TCD"].add(tx)

            # Aplanamos el diccionario consolidado a formato tabular (AGR_1251)
            for obj, fields in role_auths.items():
                for field, values_set in fields.items():
                    for val in values_set:
                        agr_1251_rows.append({
                            'AGR_NAME': role_id,
                            'OBJECT': obj,
                            'FIELD': field,
                            'LOW': val,
                            'HIGH': '', # Simplificado para V2.0
                            'INJECTION_TYPE': 'SU24_STANDARD'
                        })
                        
        df_new_1251 = pd.DataFrame(agr_1251_rows)
        self.logger.info(f"-> Matriz AGR_1251 construida: {len(df_new_1251)} registros puros generados.")
        
        return df_new_1251
