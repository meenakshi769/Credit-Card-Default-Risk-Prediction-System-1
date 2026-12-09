import pandas as pd


def create_features(data):
    data = data.copy()

    bill_cols = [f'bill_amt{i}' for i in range(1, 7)]
    payment_cols = [f'pay_amt{i}' for i in range(1, 7)]
    pay_cols = ['pay_0', 'pay_2', 'pay_3', 'pay_4', 'pay_5', 'pay_6']

    data['total_bill_amount'] = data[bill_cols].sum(axis=1)
    data['avg_bill_amount'] = data[bill_cols].mean(axis=1)

    data['total_payment_amount'] = data[payment_cols].sum(axis=1)
    data['avg_payment_amount'] = data[payment_cols].mean(axis=1)

    data['credit_utilization'] = (
        data['bill_amt1'] / data['limit_bal'].replace(0, 1)
    )

    data['payment_to_bill_ratio'] = (
        data['pay_amt1'] / data['bill_amt1'].replace(0, 1)
    )

    data['delayed_payment_count'] = (data[pay_cols] > 0).sum(axis=1)

    return data


selected_features = [
    'limit_bal', 'age', 'pay_0', 'pay_2', 'bill_amt1',
    'pay_amt1', 'pay_amt2', 'pay_amt3', 'pay_amt4',
    'pay_amt5', 'pay_amt6', 'total_payment_amount',
    'credit_utilization', 'payment_to_bill_ratio',
    'delayed_payment_count'
]


def select_features(data):
    return data[selected_features]