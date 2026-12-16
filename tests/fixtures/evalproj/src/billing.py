class InvoiceService:
    """Gera faturas mensais e calcula impostos."""

    def create_invoice(self, customer, amount):
        tax = amount * 0.1
        return {"customer": customer, "total": amount + tax}
