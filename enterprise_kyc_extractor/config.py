"""
DocuForge Enterprise Telecom KYC - Form Layout & ROI Configuration
Normalized spatial coordinate bounding boxes for Bharti Airtel Prepaid CAF.
"""

from typing import Dict, Tuple

# Normalized coordinates format: (ymin, xmin, ymax, xmax) as fraction of (height, width)
AIRTEL_CAF_ROIS: Dict[str, Tuple[float, float, float, float]] = {
    # 1. Header & Identity Barcode
    "serial_barcode": (0.045, 0.120, 0.075, 0.245),
    "existing_barcode": (0.088, 0.530, 0.115, 0.745),
    
    # 2. Customer Passport Photo ROI (Top-Right)
    "customer_photo": (0.050, 0.790, 0.190, 0.965),

    # 3. Comb Boxes (Segmented Digit Cells)
    # 12 cells for Aadhaar
    "aadhaar_comb": (0.078, 0.142, 0.103, 0.385),
    
    # 10 cells for Mobile Number
    "mobile_comb": (0.142, 0.180, 0.166, 0.420),
    
    # 20 cells for SIM ICCID (8991...)
    "sim_iccid_comb": (0.165, 0.180, 0.188, 0.655),

    # 4. Status Checkbox ROIs
    "status_individual": (0.120, 0.185, 0.140, 0.225),
    "status_corporate": (0.120, 0.325, 0.140, 0.365),

    # 5. Personal Details Comb Boxes
    "name_first": (0.200, 0.365, 0.220, 0.640),
    "name_middle": (0.200, 0.640, 0.220, 0.785),
    "name_last": (0.200, 0.182, 0.220, 0.360),
    "father_name": (0.226, 0.182, 0.246, 0.620),
    "nationality": (0.245, 0.180, 0.270, 0.350),
    "gender_male": (0.248, 0.428, 0.268, 0.450),
    "gender_female": (0.248, 0.470, 0.268, 0.490),
    "dob_comb": (0.248, 0.535, 0.272, 0.680),

    # 6. Complete Present/Local Address Lines
    "address_house": (0.320, 0.185, 0.345, 0.440),
    "address_street": (0.342, 0.185, 0.368, 0.440),
    "address_locality": (0.342, 0.540, 0.368, 0.745),
    "address_city": (0.365, 0.185, 0.390, 0.395),
    "address_state": (0.365, 0.455, 0.390, 0.690),
    "address_pin": (0.365, 0.812, 0.388, 0.945),
    "address_alt_phone": (0.388, 0.240, 0.410, 0.440),

    # 7. Proof of Identity & Address (POI & POA)
    "poi_doc_type": (0.470, 0.182, 0.495, 0.440),
    "poi_doc_number": (0.470, 0.605, 0.495, 0.905),
    "poi_issue_date": (0.492, 0.182, 0.518, 0.360),
    "poi_issue_place": (0.492, 0.455, 0.518, 0.620),
    "poi_authority": (0.492, 0.695, 0.518, 0.865),
    "poa_doc_type": (0.515, 0.182, 0.540, 0.440),
    "poa_doc_number": (0.515, 0.605, 0.540, 0.905),
    "poa_issue_date": (0.538, 0.182, 0.562, 0.360),

    # 8. Declarations & Audit Evidence ROIs
    "customer_signature": (0.740, 0.770, 0.800, 0.965),
    "customer_sign_date": (0.780, 0.820, 0.815, 0.940),
    "retailer_stamp": (0.795, 0.620, 0.875, 0.960),
    "distributor_stamp": (0.865, 0.050, 0.945, 0.450),
    "employee_stamp": (0.870, 0.520, 0.960, 0.950),
}


# Known Circle Barcode Prefixes for Indian Telecom
TELECOM_CIRCLES = {
    "AP": "Andhra Pradesh & Telangana",
    "TN": "Tamil Nadu",
    "CH": "Chennai",
    "KA": "Karnataka",
    "KL": "Kerala",
    "MH": "Maharashtra & Goa",
    "MU": "Mumbai",
    "DL": "Delhi NCR",
    "KK": "Kolkata",
    "WB": "West Bengal",
    "GJ": "Gujarat",
    "RJ": "Rajasthan",
    "PB": "Punjab",
    "HR": "Haryana",
    "UP": "Uttar Pradesh",
}

